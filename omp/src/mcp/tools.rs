//! The tool layer: what an assistant (or any MCP client) can do to an OpenMultiPhysics model.
//!
//! Every tool works on a [`Ctx`] (the model, its file and the last results) that an [`Access`]
//! hands out: in the headless server it is an in-memory session ([`Local`]), in the GUI it is the
//! live model of the open window (edits run on the UI thread, through the normal change / undo
//! path). Components, interfaces and attributes come from the component library, so a new library
//! component is available here without any change. Results are compact text.

use super::params::{self, kind_str, match_choice, num_of, parse_value, show};
use super::summary::{self, clip};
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
    /// the model was edited (re-validate, refresh the preview, record an undo step)
    pub touched: bool,
    /// another model was loaded in place of the current one
    pub replaced: bool,
    /// `results` changed
    pub results_changed: bool,
    /// the model was written to `path` (it is no longer "unsaved")
    pub saved_now: bool,
}

impl<'a> Ctx<'a> {
    pub fn new(project: &'a mut Project, path: &'a mut Option<PathBuf>, results: &'a mut Vec<CaseResult>, results_name: &'a mut String) -> Self {
        Ctx { project, path, results, results_name, touched: false, replaced: false, results_changed: false, saved_now: false }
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
}

impl Local {
    pub fn new() -> Self {
        Local(Mutex::new(LocalState { project: Project::default(), path: None, results: vec![], results_name: String::new() }))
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
        let mut c = Ctx::new(&mut st.project, &mut st.path, &mut st.results, &mut st.results_name);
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

/// Time-stepping settings of the circuit engine (a separate object: the `set_study` schema is at the macro recursion limit).
fn circuit_step_props() -> Json {
    json!({
        "circuit_adaptive": bo("adaptive circuit step with local error control"),
        "circuit_locate_events": bo("land circuit steps on switching instants (PWM edges, diode / comparator crossings)"),
        "circuit_lte_reltol": nu("relative local error tolerance of the adaptive circuit step"),
        "circuit_lte_abstol": nu("absolute local error tolerance of the adaptive circuit step"),
        "circuit_min_step": nu("smallest adaptive circuit step [s], 0 = automatic"),
        "circuit_max_step": nu("largest adaptive circuit step [s], 0 = automatic")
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

/// All tools, with their JSON schemas.
pub fn tool_defs() -> &'static [ToolDef] {
    static DEFS: OnceLock<Vec<ToolDef>> = OnceLock::new();
    DEFS.get_or_init(build_defs)
}

pub fn tool_def(name: &str) -> Option<&'static ToolDef> {
    tool_defs().iter().find(|d| d.name == name)
}

fn build_defs() -> Vec<ToolDef> {
    use Effect::*;
    let t = |name, effect, description, schema| ToolDef { name, effect, description, schema };
    let mut v = vec![
        t("list_components", ReadOnly, "Search the component library. Without arguments lists every kind grouped by dimension and category (kind ids only); with a query or filter lists matching kinds with a one-line description. Use describe_component for interfaces, attributes, the physics a component couples and its result channels.",
            obj(json!({"query": st("words that must all occur in the kind id, name, description or physics object such as a Chrono class or Cantera reactor (e.g. 'revolute joint', 'beam', 'torque', 'IdealGasReactor')"), "dim": st("0D, 1D, 2D or 3D"), "category": st(&format!("a word of the category name: {}", category_words())), "physics": st(&format!("physics type: {}", physics_words())), "limit": int("most results (default 40)")}), &[])),
        t("describe_component", ReadOnly, "Everything needed to use a library component kind: interface names with domain (only interfaces of the same domain connect) and owner / connector role, a 'couples' line for kinds that bridge two physics (shaft<->3D body, motor<->circuit, heat<->electric ...), the result channels it produces (names and units, for the default attributes), and every attribute key with type, unit, choices, default and the full help.",
            obj(json!({"kind": st("component kind id from list_components, e.g. 'body' or 'revolute'")}), &["kind"])),
        t("model_summary", ReadOnly, "The open model in compact form: study, cases and case parameters, every component (id, name, kind, attributes that differ from the defaults), every connection and the number of model-check issues.",
            obj(json!({}), &[])),
        t("get_component", ReadOnly, "All attributes (with current values), interfaces and connections of one component.",
            obj(json!({"component": comp_ref("component id or name")}), &["component"])),
        t("add_component", Edits, "Place a component of a library kind on the model map. Optionally set attributes and connect it to another component in the same call (interfaces are chosen automatically when the pair is obvious). Returns the new id and the interfaces.",
            obj(json!({"kind": st("component kind id (list_components)"), "name": st("unique name (default: generated)"), "params": json!({"type": "object", "description": "attributes to set, key -> value (see set_params for value formats)"}), "connect_to": comp_ref("existing component to connect to"), "interface": st("interface of the new component for connect_to"), "connect_interface": st("interface of connect_to"), "x": nu("map x of the box centre, canvas units (default: next free slot of a 150 x 120 grid; boxes are 76 x 60; x grows right). arrange_layout replaces it"), "y": nu("map y of the box centre, canvas units (grows down)")}), &["kind"])),
        t("remove_component", Edits, "Delete a component and its connections.",
            obj(json!({"component": comp_ref("component id or name")}), &["component"])),
        t("rename_component", Edits, "Rename a component (names are unique).",
            obj(json!({"component": comp_ref("component id or name"), "name": st("new name")}), &["component", "name"])),
        t("set_params", Edits, "Set one or more attributes of a component. Values: numbers (SI units unless the attribute says otherwise), vec3 as [x, y, z], booleans, choice names (case-insensitive), \"[param]\" to reference a case parameter, functions of time as a number (constant), \"sine(amp, freq_hz)\", {\"type\":\"sine\",\"amp\":1,\"freq\":2}, {\"type\":\"step\",\"t0\":0,\"y0\":0,\"t1\":1,\"y1\":5}, {\"type\":\"pulse\",\"t_on\":0,\"t_off\":0.1,\"value\":1}, {\"type\":\"ramp\",\"y0\":0,\"slope\":1}, {\"type\":\"poly\",\"c\":[0,1]} or a table [[x, y], …]. All values are checked before any is applied.",
            obj(json!({"component": comp_ref("component id or name"), "params": json!({"type": "object", "description": "attribute key (or label) -> value"})}), &["component", "params"])),
        t("set_param", Edits, "Set a single attribute (same value formats as set_params).",
            obj(json!({"component": comp_ref("component id or name"), "key": st("attribute key"), "value": any("new value")}), &["component", "key", "value"])),
        t("connect", Edits, "Wire interfaces together. Interfaces may be omitted when the pair is unambiguous (otherwise the compatible pairs are listed). Only interfaces of the same domain connect; the model rules are checked. Use 'links' for several connections at once.",
            obj(json!({"a": comp_ref("first component"), "b": comp_ref("second component"), "interface_a": st("interface of a"), "interface_b": st("interface of b"), "links": json!({"type": "array", "description": "several connections: [{a, b, interface_a?, interface_b?}, …]", "items": {"type": "object"}})}), &[])),
        t("disconnect", Edits, "Remove the connections between two components (or, with only 'a', all connections of that component; with interface_a, of that interface).",
            obj(json!({"a": comp_ref("component"), "b": comp_ref("other component (optional)"), "interface_a": st("only connections at this interface of a"), "interface_b": st("only connections at this interface of b")}), &["a"])),
        t("set_study", Edits, "Study and solver settings: kind (transient, static, modal, frequency = steady-state frequency-domain / AC sweep), time range and step, output interval, integrator, solver, gravity, modal and frequency-sweep settings, contact settings, electrical circuit engine settings (circuit_*), chemistry numerics (chem_*, ignition_rise, flame_*). The Run Setup of the app shows only the settings of the physics in the model. Only the given fields change.",
            obj(json!({
                "kind": st("transient | static | modal | frequency (frequency is the app's \"Steady State (Frequency Domain)\": a harmonic sweep, and the AC sweep of a circuit). Static and modal studies ignore circuits, heat networks and gas networks; CFD runs in transient only"), "t_end": nu("end time [s]"), "dt": nu("time step [s], at least 1e-8 (scientific notation such as 1e-6 is fine)"), "out_dt": nu("output interval [s], at least 1e-8"),
                "integrator": st("euler_linearized | euler_implicit | hht | newmark"), "solver": st("sparse_qr | sparse_lu | pardiso | mumps | admm | bb | apgd | psor"),
                "gravity": json!({"type": "array", "items": {"type": "number"}, "description": "[gx, gy, gz] m/s²"}), "max_iters": int("Newton iterations"), "tol": nu("solver tolerance"),
                "n_modes": int("number of modes (modal)"), "damped_modal": bo("damped modes"), "modal_preload": bo("static pre-load before the modal analysis"), "static_nonlinear": bo("nonlinear static"),
                "f_min": nu("sweep start [Hz]"), "f_max": nu("sweep end [Hz]"), "n_freq": int("sweep points"), "freq_log": bo("logarithmic spacing"), "loss_factor": nu("structural loss factor η"),
                "contact_method": st("smc | nsc"), "contact_model": st("hertz | hooke | flores | coulomb"), "multicore": st("auto | on | off"), "threads": int("OpenMP threads (0 = all)"),
                "collision_envelope": nu("m (0 = automatic: NSC half the smallest half dimension of each body, at most 0.03; SMC none)"), "collision_margin": nu("m (0 = automatic: 2 % of the smallest half dimension of each body, at most 0.01)"), "stiff_contact": bo("SMC contact Jacobians in the implicit integration (stable for stiff contacts at large steps; needs a direct solver; impacts lose restitution through numerical damping at coarse steps)"),
                "circuit_method": st("tr_bdf2 | trapezoidal | bdf2 | backward_euler (circuit integration rule)"), "circuit_step": nu("circuit time step [s], 0 = automatic, else at least 1e-8"), "circuit_sw_points": nu("circuit steps per switching period"),
                "circuit_max_iter": int("circuit iterations per step"), "circuit_reltol": nu("circuit relative tolerance"), "circuit_abstol": nu("circuit absolute tolerance"), "circuit_dc_init": bo("start the transient circuit from its DC operating point"), "ambient_temperature": nu("ambient temperature of the circuit self-heating models [°C]"),
                "chem_rtol": nu("Cantera reactor relative tolerance (0 = default)"), "chem_atol": nu("Cantera reactor absolute tolerance (0 = default)"), "ignition_rise": nu("temperature rise [K] that marks an ignition"),
                "flame_transport": st("mixture_averaged | multicomponent | unity_lewis"), "flame_ratio": nu("flame grid refinement ratio"), "flame_slope": nu("flame grid refinement slope"), "flame_curve": nu("flame grid refinement curve")}), &[]).with_props(circuit_step_props())),
        t("set_model_info", Edits, "Rename the model or change its description.",
            obj(json!({"name": st("model name"), "description": st("description")}), &[])),
        t("set_case_param", Edits, "Create or change a case parameter (a named value with one entry per case). Attributes refer to it as \"[name]\". 'values' with more entries than there are cases adds cases; a single 'value' applies to every case.",
            obj(json!({"name": st("parameter name"), "values": json!({"type": "array", "items": {"type": "number"}, "description": "one value per case"}), "value": nu("same value in every case"), "unit": st("unit text"), "description": st("description")}), &["name"])),
        t("remove_case_param", Edits, "Delete a case parameter.", obj(json!({"name": st("parameter name")}), &["name"])),
        t("update_case", Edits, "Rename a case or activate / deactivate it (only active cases run).",
            obj(json!({"case": int("case index (see model_summary)"), "name": st("new name"), "active": bo("run this case")}), &["case"])),
        t("add_case", Edits, "Add a case (it copies the parameter values of the last case).", obj(json!({"name": st("case name")}), &[])),
        t("remove_case", Edits, "Delete a case.", obj(json!({"case": int("case index (see model_summary)")}), &["case"])),
        t("arrange_layout", Edits, "Tidy the whole model map so people can follow it: components go into lanes by physics (controllers on top, then electrical, refrigerant, gas, CFD, shaft, 3D mechanics, acoustics, heat at the bottom) with the energy / signal flow left to right, grounds and boundary conditions beside what they act on, box sizes by role (central parts and devices larger, grounds and probes compact), and bend points for lines that would run through a box. Replaces every position and box size, so call it after the last add_component (again after later changes) on models you built, and not on a map the user arranged by hand unless asked. Returns what is left: box overlaps, lines through boxes, line crossings, label collisions (aim for 0 overlaps and 0 lines through boxes, few crossings).", obj(json!({}), &[])),
        t("validate_model", ReadOnly, "Run the model checks and list errors and warnings (errors block a run).", obj(json!({}), &[])),
        t("run_study", Runs, "Validate and run the study on the active cases (or the given case indices); returns compact results: per channel final / min / max, modes, spectrum peaks, metrics, error and log tail. Can take minutes for large models; the results also open in the app's Results view. Use get_results for more.",
            obj(json!({"cases": json!({"type": "array", "items": {"type": "integer"}, "description": "case indices to run (default: all active cases)"}), "query": st("only report channels / spectra whose component or name contains this text"), "max_channels": int("most channels reported per case (default 24)"), "timeout_s": nu("stop after this many seconds (default 900)")}), &[])),
        t("get_results", ReadOnly, "Results of the last run: the same summary as run_study for a case or filter, or with 'samples' the time series of the matching channels (at most 6 channels, 60 samples).",
            obj(json!({"case": int("case index (default: all)"), "query": st("filter channels / spectra by component or name text"), "samples": int("return this many evenly spaced samples of each matching channel"), "max_channels": int("most channels (default 24)")}), &[])),
        t("list_examples", ReadOnly, leak(format!("Search the built-in example models, which are grouped by physics ({}; an example belongs to every physics it simulates) and then by problem type (topic). Without a query or physics lists the groups and topics; with a query (words matched against id, name, topic, physics, dimension, Chrono demo) and/or a physics filter lists matching examples.", physics_words())),
            obj(json!({"query": st("search words"), "physics": st(&format!("only examples of this physics: {}", physics_words())), "limit": int("most results (default 25)")}), &[])),
        t("load_example", Replaces, "Open a built-in example model (replaces the open model; the app can undo it).", obj(json!({"name": st("example id, number or part of its name (list_examples)")}), &["name"])),
        t("new_model", Replaces, "Start an empty model.", obj(json!({"name": st("model name")}), &[])),
        t("open_model", Files, "Open a model file (.json or .ompr, with results if it has any); replaces the open model.", obj(json!({"path": st("file path")}), &["path"])),
        t("save_model", Files, "Save the model to a .json file, or to a .ompr file together with the last results (with_results).", obj(json!({"path": st("file path (default: the file the model came from)"), "with_results": bo("store the results too (.ompr)")}), &[])),
    ];
    // subassemblies (groups of components with exposed ports and parameters)
    v.extend(super::sub::defs());
    v
}

/// Checks `args` against a tool's schema: object, required keys, no unknown keys, types, enums.
pub fn check_args(def: &ToolDef, args: &Json) -> Result<(), String> {
    let Some(a) = args.as_object() else { return Err(format!("arguments of {} must be an object", def.name)) };
    let props = def.schema["properties"].as_object().cloned().unwrap_or_default();
    for r in def.schema["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str()) {
        if a.get(r).is_none_or(|v| v.is_null()) {
            return Err(format!("{}: missing required argument '{r}'", def.name));
        }
    }
    for (k, v) in a {
        let Some(p) = props.get(k) else {
            let keys: Vec<&String> = props.keys().collect();
            return Err(format!("{}: unknown argument '{k}'; arguments: {}", def.name, keys.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(", ")));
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
            return Err(format!("{}: argument '{k}' must be of type {} (got {})", def.name, types.join(" or "), clip(&v.to_string(), 60)));
        }
    }
    Ok(())
}

/// Arguments under their former names are still accepted: they are renamed before the schema check. A new name that
/// is given as well wins. "port" became "interface" in every tool (also inside the items of `links`); `update_case`
/// and `remove_case` took the case as `index` (now `case`, as in `get_results`) and `run_study` filtered with
/// `channels` (now `query`, as in `get_results`).
fn former_names(tool: &str, mut args: Json) -> Json {
    const RENAMED: [(&str, &str); 4] = [("port_a", "interface_a"), ("port_b", "interface_b"), ("connect_port", "connect_interface"), ("port", "interface")];
    // (tool, former name, name)
    const TOOL_RENAMED: [(&str, &str, &str); 3] = [("update_case", "index", "case"), ("remove_case", "index", "case"), ("run_study", "channels", "query")];
    fn rename(o: &mut serde_json::Map<String, Json>, pairs: &[(&str, &str)]) {
        for (old, new) in pairs {
            if let Some(v) = o.remove(*old)
                && !o.contains_key(*new)
            {
                o.insert(new.to_string(), v);
            }
        }
    }
    let own: Vec<(&str, &str)> = TOOL_RENAMED.iter().filter(|(t, _, _)| *t == tool).map(|(_, old, new)| (*old, *new)).collect();
    if let Some(o) = args.as_object_mut() {
        rename(o, &RENAMED);
        rename(o, &own);
        for l in o.get_mut("links").and_then(|l| l.as_array_mut()).into_iter().flatten() {
            if let Some(lo) = l.as_object_mut() {
                rename(lo, &RENAMED);
            }
        }
    }
    args
}

/// Runs a tool and returns its text result, or the error text. Model edits go through `acc`.
pub fn call_tool(acc: &dyn Access, name: &str, args: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let def = tool_def(name).ok_or_else(|| format!("unknown tool '{name}'; tools: {}", tool_defs().iter().map(|d| d.name).collect::<Vec<_>>().join(", ")))?;
    let args = if args.is_null() { json!({}) } else { former_names(name, args.clone()) };
    check_args(def, &args)?;
    let out = if name == "run_study" {
        run_study(acc, &args, cancel)
    } else {
        let (n, a) = (name.to_string(), args.clone());
        let effect = def.effect;
        acc.edit(name, Box::new(move |c| edit_tool(c, &n, &a, effect).map(Json::String))).map(|j| j.as_str().unwrap_or("").to_string())
    };
    out.map(|s| clip(&s, MAX_OUT)).map_err(|e| clip(&e, 3000))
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
/// A time step / interval argument: finite and at least the smallest supported step (1e-8 s).
fn step_arg(a: &Json, k: &str) -> Result<Option<f64>, String> {
    match f_arg(a, k)? {
        Some(x) if x < 0.0 => Err(format!("'{k}' must not be negative")),
        Some(x) if x < crate::model::MIN_TIME_STEP => Err(format!("'{k}' must be at least {} s", fmt_num(crate::model::MIN_TIME_STEP))),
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

fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// The component a name / id refers to.
pub(super) fn find(p: &Project, v: &Json) -> Result<u32, String> {
    let miss = |what: String| {
        let names: Vec<String> = p.components.iter().take(14).map(|c| format!("{} (#{})", c.name, c.id)).collect();
        format!("no component {what}; components: {}{}", if names.is_empty() { "(none)".into() } else { names.join(", ") }, if p.components.len() > 14 { ", …" } else { "" })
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
        #[allow(unreachable_patterns)]
        other => other.name(),
    }
}

pub(super) fn interfaces_str(interfaces: &[library::InterfaceDef]) -> String {
    interfaces.iter().map(|x| format!("{} ({}, {})", x.name, dom(x.domain), if x.owner { "owner" } else { "connector" })).collect::<Vec<_>>().join("; ")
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
            let mut near: Vec<&str> = def.params.iter().filter(|p| norm(p.key).contains(&n) || norm(p.label).contains(&n) || n.contains(&norm(p.key))).map(|p| p.key).collect();
            near.truncate(6);
            let all: Vec<&str> = def.params.iter().map(|p| p.key).collect();
            format!("'{}' has no attribute '{key}'{}; attributes: {}", def.kind, if near.is_empty() { String::new() } else { format!(" (did you mean {}?)", near.join(", ")) }, all.join(", "))
        })
}

// ---------------------------------------------------------------------------------------------
// dispatch
// ---------------------------------------------------------------------------------------------

fn edit_tool(c: &mut Ctx, name: &str, a: &Json, effect: Effect) -> Result<String, String> {
    let r = match name {
        "list_components" => list_components(a),
        "describe_component" => describe_component(a),
        "model_summary" => Ok(model_summary(c)),
        "get_component" => get_component(c, a),
        "add_component" => add_component(c, a),
        "remove_component" => {
            let id = find_arg(c.project, a, "component")?;
            let n = name_of(c.project, id);
            c.project.remove(id);
            Ok(format!("removed {n}"))
        }
        "rename_component" => {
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
        "set_params" => {
            let id = find_arg(c.project, a, "component")?;
            let m = arg(a, "params").and_then(|p| p.as_object()).ok_or("'params' must be an object {key: value}")?;
            set_params(c.project, id, m)
        }
        "set_param" => {
            let id = find_arg(c.project, a, "component")?;
            let mut m = Map::new();
            m.insert(s_arg(a, "key").ok_or("missing 'key'")?.to_string(), arg(a, "value").cloned().ok_or("missing 'value'")?);
            set_params(c.project, id, &m)
        }
        "connect" => connect(c.project, a),
        "disconnect" => disconnect(c.project, a),
        "set_study" => set_study(&mut c.project.study, a),
        "set_model_info" => {
            if let Some(n) = s_arg(a, "name") {
                c.project.name = n.to_string();
            }
            if let Some(d) = s_arg(a, "description") {
                c.project.description = d.to_string();
            }
            Ok(format!("model '{}'", c.project.name))
        }
        "set_case_param" => set_case_param(c.project, a),
        "remove_case_param" => {
            let n = s_arg(a, "name").unwrap_or("");
            let len = c.project.cases.params.len();
            c.project.cases.params.retain(|p| p.name != n);
            if c.project.cases.params.len() == len { Err(format!("no case parameter '{n}'")) } else { Ok(format!("removed case parameter {n}")) }
        }
        "update_case" => {
            let i = u_arg(a, "case")?.unwrap_or(0);
            let n = c.project.cases.cases.len();
            let cs = c.project.cases.cases.get_mut(i).ok_or_else(|| format!("no case {i} (cases 0..{})", n.saturating_sub(1)))?;
            if let Some(nm) = s_arg(a, "name") {
                cs.name = nm.to_string();
            }
            if let Some(ac) = b_arg(a, "active")? {
                cs.active = ac;
            }
            Ok(format!("case [{i}] '{}' {}", cs.name, if cs.active { "active" } else { "inactive" }))
        }
        "add_case" => {
            c.project.cases.add_case();
            let i = c.project.cases.cases.len() - 1;
            if let Some(nm) = s_arg(a, "name") {
                c.project.cases.cases[i].name = nm.to_string();
            }
            Ok(format!("added case [{i}] '{}'", c.project.cases.cases[i].name))
        }
        "remove_case" => {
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
        "arrange_layout" => {
            *c.project = crate::demos::layout::arrange(c.project.clone());
            let q = crate::demos::layout_flow::quality(c.project);
            let n = c.project.components.len();
            let mut s = format!("model map arranged ({n} components): {} box overlaps, {} lines through boxes, {} line crossings, {} label collisions", q.overlap, q.line_box, q.line_line, q.label);
            if q.overlap + q.line_box + q.line_line + q.label > 0 {
                s += "\nto reduce what is left: remove redundant connections, or wire several parts through one common component, then arrange again";
            }
            Ok(s)
        }
        "validate_model" => Ok(validate_text(c.project)),
        "get_results" => get_results(c, a),
        "list_examples" => list_examples(a),
        "load_example" => load_example(c, a),
        "new_model" => {
            *c.project = Project::default();
            if let Some(n) = s_arg(a, "name") {
                c.project.name = n.to_string();
            }
            *c.path = None;
            c.results.clear();
            c.results_changed = true;
            c.replaced = true;
            Ok(format!("new empty model '{}'", c.project.name))
        }
        "open_model" => open_model(c, a),
        "save_model" => save_model(c, a),
        other => match super::sub::call(c, other, a) {
            Some(r) => r,
            None => Err(format!("tool '{other}' is not implemented")),
        },
    }?;
    if effect != Effect::ReadOnly {
        c.touched = true;
    }
    Ok(r)
}

// ---------------------------------------------------------------------------------------------
// library
// ---------------------------------------------------------------------------------------------

fn list_components(a: &Json) -> Result<String, String> {
    let q = s_arg(a, "query").unwrap_or("").to_lowercase();
    let dim = s_arg(a, "dim").map(|d| d.to_uppercase());
    let cat = s_arg(a, "category").map(|c| c.to_lowercase());
    let phys = match s_arg(a, "physics") {
        Some(p) => Some(library::Physics::parse(p).ok_or_else(|| format!("physics must be one of: {}", physics_words()))?),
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
        let hay = format!("{} {} {} {} {} {}", d.kind, d.name, d.description, d.physics_lib(), d.physics_object(), d.cat.name()).to_lowercase();
        words.iter().all(|w| hay.contains(w))
    };
    let lib = library::library();
    let mut s = String::new();
    if q.is_empty() && dim.is_none() && cat.is_none() && phys.is_none() {
        s += &format!("{} component kinds (describe_component for interfaces and attributes; list_components with a query for descriptions)\n", lib.len());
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
    s += &format!("{} match(es){}\n", hits.len(), if hits.len() > limit { format!(", first {limit}") } else { String::new() });
    for d in hits.iter().take(limit) {
        s += &format!("{} | {} | {} {} | {}\n", d.kind, d.name, d.dim.short(), d.cat.name(), clip(d.description.lines().next().unwrap_or(""), 110));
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
    let near: Vec<&str> = library::library().iter().filter(|d| norm(d.kind).contains(&n) || norm(d.name).contains(&n) || n.contains(&norm(d.kind))).map(|d| d.kind).take(8).collect();
    Err(format!("unknown component kind '{kind}'{}; use list_components to search", if near.is_empty() { String::new() } else { format!(" (did you mean {}?)", near.join(", ")) }))
}

/// Words that select a library category in `list_components` (first word of each category name).
fn category_words() -> String {
    library::Cat::ALL.iter().map(|c| c.name().split(|ch: char| !ch.is_alphanumeric()).next().unwrap_or("").to_lowercase()).collect::<Vec<_>>().join(", ")
}

/// Words that select a physics type in `list_components` / `list_examples`.
fn physics_words() -> String {
    library::Physics::ALL.iter().map(|p| p.name().split(|ch: char| !ch.is_alphanumeric()).next().unwrap_or("").to_lowercase()).collect::<Vec<_>>().join(", ")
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
    Some(format!("couples: {}; each interface connects only to interfaces of its own domain, so this component is the bridge between them", parts.join(" | ")))
}

fn describe_component(a: &Json) -> Result<String, String> {
    let d = kind_or_suggest(s_arg(a, "kind").unwrap_or(""))?;
    let mut s = format!("{} — {} ({} {}; {})\n{}\n", d.kind, d.name, d.dim.short(), d.cat.name(), d.physics_ref(), d.description);
    s += &format!("interfaces: {}\n", interfaces_str(&d.interfaces));
    if let Some(c) = couples_line(d) {
        s += &format!("{c}\n");
    }
    if d.kind.starts_with("fe_") || d.kind == "plate" {
        s += "(finite element parts also get one owner interface per connection area; geometry and meshing are edited in the app's FE part editor)\n";
    }
    match super::channels::channels_of(d.kind) {
        Some(ch) => s += &format!("result channels (default attributes; each is reported as 'component name | channel'): {}\n", ch.iter().map(|(n, u)| if u.is_empty() || u == "-" { n.clone() } else { format!("{n} [{u}]") }).collect::<Vec<_>>().join(", ")),
        None => s += &format!("result channels: {}\n", super::channels::note(d.kind)),
    }
    s += "attributes (key: type, default; * = shown only under a condition):\n";
    for p in &d.params {
        let cond = if p.show.is_some() { "*" } else { "" };
        let help = crate::docs::param_help(d.kind, p.key).replace("\n\n", " ").replace('\n', " ");
        s += &format!("  {}{}: {}, default {}{}\n", p.key, cond, kind_str(&p.kind), show(&p.default), if help.is_empty() { String::new() } else { format!(" — {}", clip(&help, 350)) });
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
        StudyKind::Transient => t += &format!(", t_end={} s, dt={} s, out_dt={} s, {}", fmt_num(s.t_end), fmt_num(s.dt), fmt_num(s.out_dt), s.integrator.name()),
        StudyKind::Static => t += &format!(", {}", if s.static_nonlinear { "nonlinear" } else { "linear" }),
        StudyKind::Modal => t += &format!(", {} modes{}{}", s.n_modes, if s.damped_modal { ", damped" } else { "" }, if s.modal_preload { ", with static pre-load" } else { "" }),
        StudyKind::Frequency => t += &format!(", {}–{} Hz, {} points{}, loss factor {}", fmt_num(s.f_min), fmt_num(s.f_max), s.n_freq, if s.freq_log { " (log)" } else { "" }, fmt_num(s.loss_factor)),
    }
    t += &format!("; solver {}; gravity ({}, {}, {})", s.linear_solver().name().split(' ').next().unwrap_or(""), fmt_num(s.gravity[0]), fmt_num(s.gravity[1]), fmt_num(s.gravity[2]));
    t
}

fn model_summary(c: &Ctx) -> String {
    let p = &*c.project;
    let issues = crate::subassembly::validate(p);
    let ne = issues.iter().filter(|i| i.error).count();
    let mut s = format!("model '{}'{}: {} components, {} connections", p.name, if p.description.is_empty() { String::new() } else { format!(" ({})", clip(&p.description, 120)) }, p.components.len(), p.connections.len());
    if let Some(f) = c.path.as_ref() {
        s += &format!("; file {}", f.display());
    }
    if !p.nav.is_empty() {
        s += &format!("\nopen level: inside the subassembly {} (the components and connections listed are those inside; exit_subassembly goes back)", crate::subassembly::breadcrumb(p).join(" > "));
    }
    if !p.subs.is_empty() {
        s += &format!("\nsubassemblies: {} (list_subassemblies for ports and parameters)", p.subs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", "));
    }
    s += &format!("\n{}\n", study_str(&p.study));
    s += &format!("cases: {}\n", p.cases.cases.iter().enumerate().map(|(i, c)| format!("[{i}] {}{}", c.name, if c.active { "" } else { " (inactive)" })).collect::<Vec<_>>().join(", "));
    for cp in &p.cases.params {
        s += &format!("  case param {}{}: {}\n", cp.name, if cp.unit.is_empty() { String::new() } else { format!(" [{}]", cp.unit) }, cp.values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", "));
    }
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
        s += &format!("  #{} {} [{}]{}{}\n", comp.id, comp.name, comp.kind, if ch.is_empty() { String::new() } else { format!(" {}", ch.join(", ")) }, if more > 0 { format!(", … +{more}") } else { String::new() });
    }
    if p.components.len() > 150 {
        s += &format!("  … {} more\n", p.components.len() - 150);
    }
    s += "connections:\n";
    for cn in p.connections.iter().take(200) {
        s += &format!("  {}\n", conn_str(p, cn));
    }
    if p.connections.len() > 200 {
        s += &format!("  … {} more\n", p.connections.len() - 200);
    }
    s += &format!("model check: {ne} error(s), {} warning(s){}\n", issues.len() - ne, if issues.is_empty() { String::new() } else { " (validate_model lists all)".into() });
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
    let mut s = format!("#{} {} [{}] at ({:.0}, {:.0})\n", comp.id, comp.name, comp.kind, comp.pos[0], comp.pos[1]);
    if let Some(r) = &comp.sub {
        s += &format!("instance of the subassembly '{}' (enter_subassembly opens its inside); the attributes are its exposed parameters\n", r.def);
    }
    if !comp.note.is_empty() {
        s += &format!("note: {}\n", clip(&comp.note, 200));
    }
    s += "attributes:\n";
    if let Some(d) = def {
        for pd in &d.params {
            let v = comp.params.get(pd.key).unwrap_or(&pd.default);
            let vis = pd.visible_in(comp, Some(p.study.kind));
            s += &format!("  {} = {}{}\n", pd.key, show(v), if vis { "" } else { "   (inactive under the current settings)" });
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
            .filter_map(|cn| if cn.a.comp == id && cn.a.interface == pt.name { Some(format!("{}.{}", name_of(p, cn.b.comp), cn.b.interface)) } else if cn.b.comp == id && cn.b.interface == pt.name { Some(format!("{}.{}", name_of(p, cn.a.comp), cn.a.interface)) } else { None })
            .collect();
        s += &format!("  {} ({}, {}){}\n", pt.name, dom(pt.domain), if pt.owner { "owner" } else { "connector" }, if to.is_empty() { " — not connected".into() } else { format!(" — {}", to.join(", ")) });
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
    if let Some(m) = arg(a, "params") {
        for (k, v) in m.as_object().ok_or("'params' must be an object")? {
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
        (Some(x), None) => [x as f32, free_slot(p)[1]],
        (None, Some(y)) => [free_slot(p)[0], y as f32],
        (None, None) => free_slot(p),
    };
    let id = p.add(def.kind, pos);
    if let Some(n) = name {
        p.rename(id, &n);
    }
    for ((k, v), j) in vals.into_iter().zip(jsons) {
        store_fn_exprs(p, id, k, j, &v);
        p.set(id, k, v);
    }
    let mut s = format!("added #{id} '{}' [{}]; interfaces: {}", name_of(p, id), def.kind, interfaces_str(&p.interfaces(id)));
    if let Some(t) = target {
        match connect_ids(p, t, id, s_arg(a, "connect_interface"), s_arg(a, "interface")) {
            Ok(m) => s += &format!("\n{m}"),
            Err(e) => s += &format!("\nnot connected: {e}"),
        }
    }
    Ok(s)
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
    for (k, v) in m {
        let pd = lookup_param(def, k)?;
        vals.push((pd, parse_value(pd, v)?));
        jsons.push(v);
    }
    let kind = p.study.kind;
    let mut notes = vec![];
    let mut undefined: Vec<String> = vec![];
    for ((pd, v), j) in vals.iter().zip(&jsons) {
        // an attribute text can be an expression: every parameter it names must exist
        if let Value::Param(n) = v {
            let whole = n.trim().to_string();
            if p.cases.params.iter().any(|x| x.name == whole) {
                // a defined name taken as it is
            } else {
                undefined.extend(omp_expr_names(n).into_iter().filter(|u| !p.cases.params.iter().any(|x| &x.name == u)));
            }
        }
        // "[expression]" fields of a function value
        store_fn_exprs(p, id, pd.key, j, v);
        if let Some(c) = p.comp(id) {
            for t in c.fn_exprs.values() {
                undefined.extend(omp_expr_names(t).into_iter().filter(|u| !p.cases.params.iter().any(|x| &x.name == u)));
            }
        }
        p.set(id, pd.key, v.clone());
    }
    let comp = p.comp(id).ok_or("no such component")?;
    let mut s = format!("{}: set {}", comp.name, vals.iter().map(|(pd, v)| format!("{}={}", pd.key, clip(&show(v), 60))).collect::<Vec<_>>().join(", "));
    for (pd, _) in &vals {
        if !pd.visible_in(comp, Some(kind)) {
            let cond = |d: &Option<(&'static str, &'static [&'static str])>| d.map(|(k, v)| format!("{k} = {}", v.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(" or ")));
            let need: Vec<String> = [cond(&pd.show), cond(&pd.show2)].into_iter().flatten().filter(|c| !c.starts_with('@')).collect();
            notes.push(format!(
                "'{}' has no effect under the current settings of this component or study{}",
                pd.key,
                if need.is_empty() { String::new() } else { format!(": it applies when {} (set that attribute first)", need.join(" and ")) }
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
            if x.domain != y.domain && !crate::thermal_net::heat_fe_pair(p.comp(ia).map(|c| c.kind.as_str()).unwrap_or(""), x, p.comp(ib).map(|c| c.kind.as_str()).unwrap_or(""), y) {
                continue;
            }
            same_domain = true;
            let (ra, rb) = (InterfaceRef { comp: ia, interface: x.name.clone() }, InterfaceRef { comp: ib, interface: y.name.clone() });
            let why = if p.connections.iter().any(|c| (c.a == ra && c.b == rb) || (c.a == rb && c.b == ra)) { "already connected".to_string() } else { validate::check_connection(p, &ra, &rb).err().unwrap_or_else(|| "no free interface".into()) };
            let line = format!("{na}.{} — {nb}.{}: {why}", x.name, y.name);
            if !reasons.contains(&line) {
                reasons.push(line);
            }
        }
    }
    if same_domain {
        return format!("cannot connect {na} and {nb}: {}", reasons.iter().take(4).cloned().collect::<Vec<_>>().join("; "));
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
    for x in &da {
        for y in &db {
            for k in library::library() {
                if k.interfaces.iter().any(|q| q.domain == *x) && k.interfaces.iter().any(|q| q.domain == *y) && !bridges.contains(&k.kind) {
                    bridges.push(k.kind);
                }
            }
        }
    }
    bridges.truncate(8);
    format!(
        "cannot connect {na} and {nb}: their interfaces are in different domains ({na}: {}; {nb}: {}) and only interfaces of the same domain connect{}. Interfaces of {na}: {}; interfaces of {nb}: {}",
        names(&da),
        names(&db),
        if bridges.is_empty() { ". No single component bridges them: chain through a middle domain (for example a motor to a 1D shaft, then shaft_body to a 3D body)".to_string() } else { format!(". Components that bridge them: {} (describe_component shows how)", bridges.join(", ")) },
        interfaces_str(&interfaces_a),
        interfaces_str(&interfaces_b)
    )
}

fn connect_ids(p: &mut Project, ia: u32, ib: u32, pa: Option<&str>, pb: Option<&str>) -> Result<String, String> {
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
                    format!("ambiguous: give interface_a / interface_b. Valid pairs (a.interface — b.interface): {}", pairs.iter().take(10).map(|(x, y)| format!("{x} — {y}")).collect::<Vec<_>>().join("; "))
                });
            }
        },
    };
    let (ra, rb) = (InterfaceRef { comp: ia, interface: xa.clone() }, InterfaceRef { comp: ib, interface: xb.clone() });
    validate::check_connection(p, &ra, &rb)?;
    if !p.connect_auto((ia, &xa), (ib, &xb)) {
        return Err(format!("{}.{xa} — {}.{xb} are connected already", name_of(p, ia), name_of(p, ib)));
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
            connect_ids(p, ia, ib, s_arg(l, "interface_a"), s_arg(l, "interface_b"))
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

fn disconnect(p: &mut Project, a: &Json) -> Result<String, String> {
    let ia = find_arg(p, a, "a")?;
    let ib = match arg(a, "b") {
        Some(v) => Some(find(p, v)?),
        None => None,
    };
    let (pa, pb) = (s_arg(a, "interface_a").map(|x| interface_of(p, ia, x)).transpose()?, match (ib, s_arg(a, "interface_b")) {
        (Some(b), Some(x)) => Some(interface_of(p, b, x)?),
        _ => None,
    });
    let before = p.connections.len();
    let mut removed = vec![];
    let all = std::mem::take(&mut p.connections);
    for cn in all {
        let (x, y) = if cn.a.comp == ia { (&cn.a, &cn.b) } else if cn.b.comp == ia { (&cn.b, &cn.a) } else {
            p.connections.push(cn);
            continue;
        };
        let m = pa.as_ref().is_none_or(|q| &x.interface == q) && ib.is_none_or(|b| y.comp == b) && pb.as_ref().is_none_or(|q| &y.interface == q);
        if m {
            removed.push(format!("{}.{} — {}.{}", name_of(p, cn.a.comp), cn.a.interface, name_of(p, cn.b.comp), cn.b.interface));
        } else {
            p.connections.push(cn);
        }
    }
    if p.connections.len() == before {
        return Err("no such connection".into());
    }
    Ok(format!("disconnected {}", removed.join("; ")))
}

fn set_study(s: &mut Study, a: &Json) -> Result<String, String> {
    let mut next = s.clone();
    if let Some(k) = s_arg(a, "kind") {
        let n = norm(k);
        next.kind = if n.contains("transient") || n.contains("dynamic") || n.contains("time") {
            StudyKind::Transient
        } else if n.contains("static") {
            StudyKind::Static
        } else if n.contains("modal") || n.contains("modes") || n.contains("eigen") {
            StudyKind::Modal
        } else if n.contains("freq") || n.contains("harmonic") || n.contains("steadystate") {
            StudyKind::Frequency
        } else {
            return Err("kind must be transient, static, modal or frequency".into());
        };
    }
    if let Some(v) = pos_arg(a, "t_end")? {
        next.t_end = v;
    }
    if let Some(v) = step_arg(a, "dt")? {
        next.dt = v;
    }
    if let Some(v) = step_arg(a, "out_dt")? {
        next.out_dt = v;
    }
    if let Some(v) = s_arg(a, "integrator") {
        next.integrator = match norm(v).as_str() {
            "eulerimplicitlinearized" | "linearized" | "eulerlinearized" | "eulerimplicitlinear" => Integrator::EulerImplicitLinearized,
            "eulerimplicit" | "euler" | "newton" | "eulerimplicitnewton" => Integrator::EulerImplicit,
            "hht" | "hhtalpha" | "hhtα" => Integrator::Hht,
            "newmark" => Integrator::Newmark,
            _ => return Err("integrator must be euler_linearized, euler_implicit, hht or newmark".into()),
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
        next.circuit.method = crate::model::CircuitMethod::parse(v).ok_or("circuit_method must be tr_bdf2, trapezoidal, bdf2 or backward_euler")?;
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
        next.circuit.min_step = v.max(0.0);
    }
    if let Some(v) = f_arg(a, "circuit_max_step")? {
        next.circuit.max_step = v.max(0.0);
    }
    if let Some(v) = f_arg(a, "circuit_step")? {
        if v != 0.0 && !(v.is_finite() && v >= crate::model::MIN_TIME_STEP) {
            return Err(format!("'circuit_step' must be 0 (automatic) or at least {} s", fmt_num(crate::model::MIN_TIME_STEP)));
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
    if let Some(v) = pos_arg(a, "flame_curve")? {
        next.chem.flame_curve = v;
    }
    let mut warn = String::new();
    if !next.linear_solver().available() {
        warn = format!("\nnote: solver {} is not available in this build", next.linear_solver().name());
    }
    if next.kind == StudyKind::Transient && next.out_dt < next.dt {
        warn += "\nnote: out_dt is smaller than dt (output is written every step)";
    }
    *s = next;
    Ok(format!("{}{warn}", study_str(s)))
}

fn set_case_param(p: &mut Project, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name").unwrap_or("").trim().to_string();
    if name.is_empty() || name.contains(['[', ']', ',']) {
        return Err("a parameter name is plain text without brackets or commas".into());
    }
    let values: Option<Vec<f64>> = match arg(a, "values") {
        Some(v) => Some(v.as_array().ok_or("'values' must be a list of numbers")?.iter().map(|x| num_of(x).ok_or("'values' must be numbers")).collect::<Result<_, _>>()?),
        None => None,
    };
    let single = f_arg(a, "value")?;
    let ncase = p.cases.cases.len();
    let new_vals: Option<Vec<f64>> = match (values, single) {
        (Some(v), _) if v.is_empty() => return Err("'values' is empty".into()),
        (Some(v), _) if v.len() == 1 => Some(vec![v[0]; ncase]),
        (Some(v), _) if v.len() < ncase => return Err(format!("{} values for {ncase} cases: give one per case (or a single 'value')", v.len())),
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
    Ok(format!("case param {name} = [{}] over {n} case(s)", cp.values.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", ")))
}

pub(super) fn validate_text(p: &Project) -> String {
    let mut issues = crate::subassembly::validate(p);
    issues.sort_by_key(|i| !i.error);
    if issues.is_empty() {
        return "model check: no issues; ready to run".into();
    }
    let ne = issues.iter().filter(|i| i.error).count();
    let mut s = format!("model check: {ne} error(s), {} warning(s){}\n", issues.len() - ne, if ne > 0 { " (errors block a run)" } else { "" });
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
        Some(p) => Some(library::Physics::parse(p).ok_or_else(|| format!("physics must be one of: {}", physics_words()))?),
        None => None,
    };
    let demos = crate::demos::demos();
    let phys = crate::demos::demo_physics();
    let pnames = |i: usize| phys[i].iter().map(|p| p.name()).collect::<Vec<_>>().join(", ");
    if q.trim().is_empty() && phys_f.is_none() {
        let mut s = format!("{} examples, grouped by physics (an example belongs to every physics it simulates), then by problem type (topic: count):\n", demos.len());
        for ph in library::Physics::ALL {
            let n = phys.iter().filter(|v| v.contains(&ph)).count();
            let topics = crate::demos::topics_in(&demos, phys, Some(ph));
            s += &format!("- {} ({n}): {}\n", ph.name(), topics.iter().map(|(t, n)| format!("{t}: {n}")).collect::<Vec<_>>().join("; "));
        }
        s += "Filter with physics (e.g. 'chemistry') and/or search with a query, e.g. 'pendulum', 'modal beam', 'vehicle', 'plate frequency'.";
        return Ok(s);
    }
    let words: Vec<&str> = q.split_whitespace().collect();
    let hits: Vec<(usize, &crate::demos::Demo)> = demos.iter().enumerate().filter(|(i, d)| {
        if phys_f.is_some_and(|p| !phys[*i].contains(&p)) {
            return false;
        }
        let hay = format!("{} {} {} {} {} {}", d.id, d.name, d.topic, d.dim, d.chrono, pnames(*i)).to_lowercase();
        words.iter().all(|w| hay.contains(w))
    }).collect();
    let mut s = format!("{} match(es){}\n", hits.len(), if hits.len() > limit { format!(", first {limit}") } else { String::new() });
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
        let hits: Vec<usize> = demos.iter().enumerate().filter(|(_, d)| norm(d.id).contains(&n) || d.name.to_lowercase().contains(&ql)).map(|(i, _)| i).collect();
        match hits.len() {
            1 => hits[0],
            0 => return Err(format!("no example matches '{q}'; use list_examples")),
            _ => return Err(format!("'{q}' matches several examples: {}", hits.iter().take(10).map(|i| demos[*i].id).collect::<Vec<_>>().join(", "))),
        }
    };
    let d = &demos[idx];
    *c.project = (d.build)();
    *c.path = None;
    c.results.clear();
    c.results_changed = true;
    c.replaced = true;
    Ok(format!("loaded example '{}' ({}): {} components, {} connections, {}", d.id, d.name, c.project.components.len(), c.project.connections.len(), study_str(&c.project.study)))
}

fn checked_path(a: &Json, default: Option<&PathBuf>, write: bool) -> Result<PathBuf, String> {
    let path = match s_arg(a, "path") {
        Some(p) => PathBuf::from(p),
        None => default.cloned().ok_or("give a 'path' (the model has no file yet)")?,
    };
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext != "json" && ext != "ompr" {
        return Err(format!("model files end in .json or .ompr (got '{}')", path.display()));
    }
    if write && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) && !parent.is_dir() {
        return Err(format!("folder {} does not exist", parent.display()));
    }
    Ok(path)
}

fn open_model(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let path = checked_path(a, None, false)?;
    let (mut p, results) = run::load_file(&path)?;
    let migrated = crate::migrate::migrate(&mut p).len();
    *c.project = p;
    *c.path = Some(path.clone());
    *c.results_name = c.project.name.clone();
    *c.results = results;
    c.results_changed = true;
    c.replaced = true;
    Ok(format!("opened {}: '{}', {} components, {} connections, {} result case(s){}", path.display(), c.project.name, c.project.components.len(), c.project.connections.len(), c.results.len(), if migrated > 0 { format!("; upgraded {migrated} item(s) from an older version") } else { String::new() }))
}

fn save_model(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let with = b_arg(a, "with_results")?.unwrap_or(false);
    let mut path = checked_path(a, c.path.as_ref(), true)?;
    if with && path.extension().is_some_and(|e| e == "json") {
        path.set_extension("ompr");
    }
    let ompr = path.extension().is_some_and(|e| e == "ompr");
    let res = (ompr && !c.results.is_empty() && *c.results_name == c.project.name).then_some(&c.results[..]);
    if with && res.is_none() {
        return Err("there are no results of this model to store; run_study first".into());
    }
    run::save_file(&path, c.project, if ompr { Some(res.unwrap_or(&[])) } else { None })?;
    let n = res.map(|r| r.len()).unwrap_or(0);
    *c.path = Some(path.clone());
    c.saved_now = true;
    Ok(format!("saved {}{}", path.display(), if n > 0 { format!(" with {n} result case(s)") } else { String::new() }))
}

// ---------------------------------------------------------------------------------------------
// running
// ---------------------------------------------------------------------------------------------

fn get_results(c: &Ctx, a: &Json) -> Result<String, String> {
    if c.results.is_empty() {
        return Err("no results yet; run_study first".into());
    }
    let q = s_arg(a, "query").unwrap_or("").to_string();
    let case = u_arg(a, "case")?;
    let rs: Vec<&CaseResult> = c.results.iter().filter(|r| case.is_none_or(|i| r.case == i)).collect();
    if rs.is_empty() {
        return Err(format!("no results for case {}; cases with results: {}", case.unwrap_or(0), c.results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ")));
    }
    let mut s = String::new();
    if let Some(n) = u_arg(a, "samples")?.filter(|n| *n > 0) {
        for r in rs {
            let ql = q.to_lowercase();
            let idx: Vec<usize> = (0..r.channels.len()).filter(|i| r.data.get(*i).is_some_and(|d| !d.is_empty())).filter(|i| ql.is_empty() || r.channels[*i].comp.to_lowercase().contains(&ql) || r.channels[*i].name.to_lowercase().contains(&ql)).collect();
            s += &format!("case [{}] '{}': {} matching channel(s){}\n", r.case, r.case_name, idx.len(), if idx.len() > 6 { ", first 6" } else { "" });
            for i in idx.iter().take(6) {
                s += &format!("  {} | {} [{}] (t: value): {}\n", r.channels[*i].comp, r.channels[*i].name, r.channels[*i].unit, summary::series(r, *i, n));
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

/// Runs the active cases (or `cases`) on a copy of the model on worker threads; the results go
/// back into the live session. `cancel` stops the solvers.
fn run_study(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let snap = acc.edit("run_study", Box::new(|c| serde_json::to_value(&*crate::subassembly::rooted(c.project)).map_err(|e| e.to_string())))?;
    let mut project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    let issues = crate::subassembly::validate(&project);
    let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&project)).collect();
    if !errors.is_empty() {
        return Err(format!("cannot run: {} model error(s):\n{}", errors.len(), errors.iter().take(15).map(|e| format!("  {e}")).collect::<Vec<_>>().join("\n")));
    }
    let warnings: Vec<String> = issues.iter().filter(|i| !i.error).map(|i| i.text(&project)).collect();
    if let Some(list) = arg(a, "cases") {
        let want: Vec<usize> = list.as_array().ok_or("'cases' must be a list of case indices")?.iter().filter_map(num_of).map(|x| x as usize).collect();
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
    std::thread::Builder::new().stack_size(64 << 20).spawn(move || run::run_all(project, c2, tx)).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut results: Vec<CaseResult> = vec![];
    let mut timed_out = false;
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(run::RunMsg::Done(r)) => results.push(*r),
            Ok(run::RunMsg::Finished) => break,
            Ok(_) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if !timed_out && t0.elapsed().as_secs_f64() > timeout {
                    timed_out = true;
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            Err(_) => break,
        }
    }
    results.sort_by_key(|r| r.case);
    let o = summary::Opts { query: s_arg(a, "query").unwrap_or("").to_string(), max_channels: u_arg(a, "max_channels")?.unwrap_or(24).max(1), log_tail: 6 };
    let mut s = summary::summarize(&results, &o);
    if timed_out {
        s = format!("stopped after the {timeout:.0} s time limit\n{s}");
    } else if cancel.load(Ordering::Relaxed) {
        s = format!("cancelled\n{s}");
    }
    if !warnings.is_empty() {
        s += &format!("model check warnings ({}; they did not block the run, check that they are intended):\n{}\n", warnings.len(), warnings.iter().take(6).map(|w| format!("  {w}")).collect::<Vec<_>>().join("\n"));
        if warnings.len() > 6 {
            s += &format!("  … {} more (validate_model)\n", warnings.len() - 6);
        }
    }
    let stored = results.clone();
    let _ = acc.edit("run_study results", Box::new(move |c| {
        *c.results = stored;
        *c.results_name = name;
        c.results_changed = true;
        Ok(Json::Null)
    }));
    Ok(s)
}

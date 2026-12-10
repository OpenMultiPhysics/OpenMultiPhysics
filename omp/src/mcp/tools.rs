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
    #[allow(clippy::too_many_arguments)]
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
        "circuit_logic_vih_frac": nu("default normalized high-input logic threshold V_IH / (V_DD - V_SS) in (0, 1) (default 0.7)")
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
        "stepping_mode": st("co-simulation stepping mode: fixed (legacy) | auto_adaptive | custom_multi_rate"),
        "accuracy_preset": st("adaptive tolerance tier: draft (dT=5 K, v_imp=0.10 m/s, eps_E=0.02) | standard (2 K, 0.05 m/s, 0.005) | tight (0.5 K, 0.01 m/s, 0.001)"),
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
        "control_dt": nu("per-physics control blocks & PID sampling interval [s] (0 = follow Study dt; larger runs at a coarser sampling cadence)")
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

/// All tools, with their JSON schemas.
pub fn tool_defs() -> &'static [ToolDef] {
    static DEFS: OnceLock<Vec<ToolDef>> = OnceLock::new();
    DEFS.get_or_init(build_defs)
}

pub fn tool_def(name: &str) -> Option<&'static ToolDef> {
    let name = canonical_tool_name(name);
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
        t("add_component", Edits, "Place a component of a library kind on the model map. Optionally set attributes and connect it to another component in the same call (interfaces are chosen automatically when the pair is obvious). When x/y are omitted and connect_to is given, places the new component aligned beside or below connect_to so wires start horizontal/vertical. Returns the new id and the interfaces.",
            obj(json!({"kind": st("component kind id (list_components)"), "name": st("unique name (default: generated)"), "params": json!({"type": "object", "description": "attributes to set, key -> value (see set_params for value formats)"}), "connect_to": comp_ref("existing component to connect to"), "interface": st("interface of the new component for connect_to"), "connect_interface": st("interface of connect_to"), "x": nu("map x of the box centre, canvas units (default: aligned with connect_to if given, else next free grid slot; boxes are 76 x 60; x grows right). arrange_layout replaces it"), "y": nu("map y of the box centre, canvas units (grows down)")}), &["kind"])),
        t("remove_component", Edits, "Delete a component and its connections.",
            obj(json!({"component": comp_ref("component id or name")}), &["component"])),
        t("rename_component", Edits, "Rename a component (names are unique).",
            obj(json!({"component": comp_ref("component id or name"), "name": st("new name")}), &["component", "name"])),
        t("move_component", Edits, "Move a component box to (x, y) canvas coordinates (box centre; x grows right, y grows down) and optionally resize it (w, h). Use to nudge a component when arrange_layout reports a remaining overlap or line-through-box, to fine-tune alignment, or to match w on vertically stacked facing components / h on horizontally adjacent facing components so parallel wires stay straight vertical or horizontal without short Z-jog segments.",
            obj(json!({"component": comp_ref("component id or name"), "x": nu("new box centre x [canvas units, grows right]"), "y": nu("new box centre y [canvas units, grows down]"), "w": nu("optional box width [canvas units, default 76, range 30..600]"), "h": nu("optional box height [canvas units, default 60, range 24..500]"), "reset_size": bo("reset box size to default (76 x 60)")}), &["component"])),
        t("set_params", Edits, "Set one or more attributes of a component. Values: numbers (SI units unless the attribute says otherwise), vec3 as [x, y, z], booleans, choice names (case-insensitive), \"[param]\" to reference a case parameter, functions of time as a number (constant), \"sine(amp, freq_hz)\", {\"type\":\"sine\",\"amp\":1,\"freq\":2}, {\"type\":\"step\",\"t0\":0,\"y0\":0,\"t1\":1,\"y1\":5}, {\"type\":\"pulse\",\"t_on\":0,\"t_off\":0.1,\"value\":1}, {\"type\":\"ramp\",\"y0\":0,\"slope\":1}, {\"type\":\"poly\",\"c\":[0,1]} or a table [[x, y], …]. All values are checked before any is applied.",
            obj(json!({"component": comp_ref("component id or name"), "params": json!({"type": "object", "description": "attribute key (or label) -> value"})}), &["component", "params"])),
        t("set_param", Edits, "Set a single attribute (same value formats as set_params).",
            obj(json!({"component": comp_ref("component id or name"), "key": st("attribute key"), "value": any("new value")}), &["component", "key", "value"])),
        t("connect", Edits, "Wire interfaces together. Interfaces may be omitted when the pair is unambiguous (otherwise the compatible pairs are listed). Only interfaces of the same domain connect; the model rules are checked. Optionally pass 'points' ([[x, y], ...]) for explicit 90° orthogonal routing. Use 'links' for several connections at once.",
            obj(json!({"a": comp_ref("first component"), "b": comp_ref("second component"), "interface_a": st("interface of a"), "interface_b": st("interface of b"), "points": json!({"type": "array", "description": "optional bend points [[x, y], ...] in canvas units for 90° orthogonal routing", "items": {"type": "array", "items": {"type": "number"}}}), "links": json!({"type": "array", "description": "several connections: [{a, b, interface_a?, interface_b?, points?}, …]", "items": {"type": "object"}})}), &[])),
        t("disconnect", Edits, "Remove the connections between two components (or, with only 'a', all connections of that component; with interface_a, of that interface).",
            obj(json!({"a": comp_ref("component"), "b": comp_ref("other component (optional)"), "interface_a": st("only connections at this interface of a"), "interface_b": st("only connections at this interface of b")}), &["a"])),
        t("set_connection_points", Edits, "Set explicit polyline bend points [[x, y], ...] on an existing connection to route it with clean 90° horizontal/vertical turns around boxes or crossings. Pass an empty list [] to clear bend points back to a direct line.",
            obj(json!({"a": comp_ref("first component"), "b": comp_ref("second component"), "interface_a": st("interface of a (optional when only one connection joins a and b)"), "interface_b": st("interface of b (optional when only one connection joins a and b)"), "points": json!({"type": "array", "description": "ordered bend points [[x, y], ...] in canvas units from a toward b (empty [] clears bend points)", "items": {"type": "array", "items": {"type": "number"}}})}), &["a", "b", "points"])),
        t("set_study", Edits, "Study and solver settings: kind (transient, static, modal, frequency = Steady State / AC sweep / time-harmonic MQS, dc_sweep = DC parametric sweep with optional nested family, buckling = linear buckling load factors and modes of the applied loads), time range and step (down to 1e-15 s for pure electrical / thermal / magnetic models without Chrono mechanics, else >= 1e-8 s), multi-rate and adaptive stepping (stepping_mode, accuracy_preset, adaptive_mech, adaptive_thermal, async_cfd, power_bond_monitor, mech_dt, cfd_dt, thermal_dt, gas_dt, hyd_dt, refrig_dt, mag_dt, control_dt), output interval, integrator, solver, gravity, modal / frequency / dc_sweep settings, contact settings, electrical circuit engine settings (circuit_*), chemistry numerics (chem_*, ignition_rise, flame_*), explicit-integrator mass lumping (explicit_lumping, explicit_ck, explicit_cr), periodic steady-state auto-stop (auto_stop_periodic, periodic_*), state checkpoint restart_file / save_checkpoint_file. The Run Setup of the app shows only the settings of the physics in the model. Only the given fields change.",
            obj(json!({
                "kind": st("transient | static | modal | frequency | dc_sweep | buckling (frequency is the app's \"Steady State (Frequency Domain)\": a harmonic sweep, AC sweep of a circuit, and time-harmonic MQS; static solves equilibrium, steady heat, magnetostatics, and circuit DC operating point; dc_sweep sweeps a circuit source/attribute with optional nested family). Modal ignores circuits, magnetics, heat, gas and refrigerant; Static ignores gas networks; CFD runs in transient only"), "t_end": nu("end time [s]"), "dt": nu("time step [s], at least 1e-8 with Chrono mechanics or 1e-15 for pure electrical / thermal / magnetic models (scientific notation such as 1e-12 is fine)"), "out_dt": nu("output interval [s], at least 1e-8 (or 1e-15 without Chrono mechanics)"),
                "integrator": st("euler_linearized | euler_implicit | hht | newmark | leapfrog | euler_explicit | euler_semi_implicit"), "solver": st("sparse_qr | sparse_lu | pardiso | mumps | admm | bb | apgd | psor"),
                "gravity": json!({"type": "array", "items": {"type": "number"}, "description": "[gx, gy, gz] m/s²"}), "max_iters": int("Newton iterations"), "tol": nu("solver tolerance"),
                "n_modes": int("number of modes (modal) or of buckling load factors (buckling)"), "damped_modal": bo("damped modes"), "modal_preload": bo("static pre-load before the modal analysis"), "static_nonlinear": bo("nonlinear static"), "static_continuation": st("load_control | arc_length (static: arc-length / Riks continuation past limit points; the applied loads and gravity are scaled by a load factor from 0 to arc_lambda_end, channel 'study / load factor')"), "arc_lambda_end": nu("arc-length: final load factor (default 1)"), "arc_dlambda": nu("arc-length: load factor increment of the first step (default 0.1)"), "arc_steps": int("arc-length: maximum number of steps (default 100)"),
                "f_min": nu("sweep start [Hz]"),  "explicit_lumping": bo("explicit integrators (leapfrog, explicit Euler, semi-implicit Euler): diagonal mass lumping"), "explicit_ck": nu("diagonal lumping penalty stiffness ck [N/m] (> 0, default 1000; rotations ck/4 N·m/rad) of every joint, attachment and partially fixed single-node support: much larger than the stiffness it holds, below 4·m/dt² for the lightest mass it acts on; fully fixed nodes are exact"), "explicit_cr": nu("diagonal lumping penalty damping cr [N·s/m] (>= 0, default 0) on the constraint velocity"),
                "auto_stop_periodic": bo("transient: stop once the channels repeat from cycle to cycle (needs periodic_period)"), "periodic_period": nu("cycle period T [s] for the periodic steady-state stop (> 0)"),
                "periodic_tol": nu("max relative cycle-to-cycle change (default 1e-3)"), "periodic_min_cycles": int("cycles to complete before the stop may trigger (default 3)"),
                "restart_file": st("path of a .omps state checkpoint to start from ('' clears)"), "save_checkpoint_file": st("path to write a .omps state checkpoint at the end of the run ('' clears)"),
                "f_max": nu("sweep end [Hz]"), "n_freq": int("sweep points"), "freq_log": bo("logarithmic spacing"), "loss_factor": nu("structural loss factor η"),
                "contact_method": st("smc | nsc"), "contact_model": st("hertz | hooke | flores | coulomb"), "multicore": st("auto | on | off"), "threads": int("OpenMP threads (0 = all)"),
                "collision_envelope": nu("m (0 = automatic: NSC half the smallest half dimension of each body, at most 0.03; SMC none)"), "collision_margin": nu("m (0 = automatic: 2 % of the smallest half dimension of each body, at most 0.01)"), "stiff_contact": bo("SMC contact Jacobians in the implicit integration (stable for stiff contacts at large steps; needs a direct solver; impacts lose restitution through numerical damping at coarse steps)"),
                "circuit_method": st("tr_bdf2 | trapezoidal | bdf2 | backward_euler (circuit integration rule)"), "circuit_step": nu("circuit time step [s], 0 = automatic, else at least 1e-15"), "circuit_sw_points": nu("circuit steps per switching period"),
                "circuit_max_iter": int("circuit iterations per step"), "circuit_reltol": nu("circuit relative tolerance"), "circuit_abstol": nu("circuit absolute tolerance"), "circuit_dc_init": bo("start the transient circuit from its DC operating point"), "ambient_temperature": nu("ambient temperature of the circuit self-heating models [°C]"),
                "chem_rtol": nu("Cantera reactor relative tolerance (0 = default)"), "chem_atol": nu("Cantera reactor absolute tolerance (0 = default)"), "ignition_rise": nu("temperature rise [K] that marks an ignition"),
                "flame_transport": st("mixture_averaged | multicomponent | unity_lewis"), "flame_ratio": nu("flame grid refinement ratio"), "flame_slope": nu("flame grid refinement slope"), "flame_curve": nu("flame grid refinement curve")}), &[]).with_props(circuit_step_props()).with_props(dc_sweep_props()).with_props(multirate_props())),
        t("set_model_info", Edits, "Rename the model or change its description.",
            obj(json!({"name": st("model name"), "description": st("description")}), &[])),
        t("set_case_param", Edits, "Create or change a case parameter (a named value with one entry per case). Attributes refer to it as \"[name]\". 'values' with more entries than there are cases adds cases; a single 'value' applies to every case.",
            obj(json!({"name": st("parameter name"), "values": json!({"type": "array", "items": {"type": "number"}, "description": "one value per case"}), "value": nu("same value in every case"), "unit": st("unit text"), "description": st("description")}), &["name"])),
        t("remove_case_param", Edits, "Delete a case parameter.", obj(json!({"name": st("parameter name")}), &["name"])),
        t("update_case", Edits, "Rename a case or activate / deactivate it (only active cases run).",
            obj(json!({"case": int("case index (see model_summary)"), "name": st("new name"), "active": bo("run this case")}), &["case"])),
        t("add_case", Edits, "Add a case (it copies the parameter values of the last case).", obj(json!({"name": st("case name")}), &[])),
        t("remove_case", Edits, "Delete a case.", obj(json!({"case": int("case index (see model_summary)")}), &["case"])),
        t("arrange_layout", Edits, "Tidy the whole model map so people can follow it: components go into aligned lanes by physics (controllers on top, then electrical, magnetic, refrigerant, gas, CFD, shaft, 3D mechanics, acoustics, heat at the bottom) with the energy / signal flow left to right, grounds and boundary conditions beside what they act on, box sizes by role (central parts and devices larger, grounds and probes compact; matching facing widths/heights where needed so parallel wires stay straight without short Z-jogs), and 90° orthogonal bend points for clean routing around boxes. Replaces every position, box size and bend point, so call it after wiring (and again after structural edits) on models you built, and not on a map the user arranged by hand unless asked. Returns a summary line plus JSON diagnostics (ok, box_overlaps, lines_through_boxes, line_crossings, label_collisions, total_length, overlapping_boxes, lines_through_boxes_detail, components, advice) so you can fix any remaining issue with move_component or set_connection_points.", obj(json!({}), &[])),
        t("validate_model", ReadOnly, "Run the model checks and list errors and warnings (errors block a run).", obj(json!({}), &[])),
        t("run_study", Runs, "Validate and run the study on the active cases (or the given case indices); returns compact results: per channel final / min / max, modes, spectrum peaks, metrics, error and log tail. Can take minutes for large models; the results also open in the app's Results view. Use get_results for more.",
            obj(json!({"cases": json!({"type": "array", "items": {"type": "integer"}, "description": "case indices to run (default: all active cases)"}), "query": st("only report channels / spectra whose component or name contains this text"), "max_channels": int("most channels reported per case (default 24)"), "timeout_s": nu("stop after this many seconds (default 900)")}), &[])),
        t("get_results", ReadOnly, "Results of the last run: the same summary as run_study for a case or filter, or with 'samples' the time series of the matching channels (at most 6 channels, 60 samples).",
            obj(json!({"case": int("case index (default: all)"), "query": st("filter channels / spectra by component or name text"), "samples": int("return this many evenly spaced samples of each matching channel"), "max_channels": int("most channels (default 24)")}), &[])),
        t("fatigue_analysis", ReadOnly, "Fatigue life of any channel of the last run treats the channel as a stress history [Pa] (stress = scale * channel + offset) and returns the damage, life and cycle statistics. Methods: 'rainflow' (ASTM E1049 rainflow + S-N + Palmgren-Miner, time domain), 'dirlik', 'narrow_band' and 'tovo_benasciutti' (spectral, from the Welch PSD of the channel) and 'steinberg' (three-band random vibration, needs z_allow and natural_frequency). The S-N curve is Basquin sigma_a = sf (2N)^b with an optional endurance limit se and mean-stress correction. Life monitor components (ctl_life_*) do the same inside a model.",
            obj(json!({"channel": st("'Component | channel' of the signal, e.g. 'Cantilever | force'"), "case": int("case index (default: the first case with results)"), "method": st("rainflow (default), dirlik, narrow_band, tovo_benasciutti or steinberg"), "scale": nu("stress [Pa] per channel unit (default 1)"), "offset": nu("stress offset [Pa] (default 0)"), "t_skip": nu("ignore the first t_skip seconds (default 0)"), "gate": nu("rainflow hysteresis gate [Pa] (default 0)"), "sf": nu("Basquin fatigue strength coefficient [Pa] (default 900e6)"), "b": nu("Basquin exponent, negative (default -0.09)"), "su": nu("ultimate strength [Pa] (for the Goodman / Gerber correction)"), "se": nu("endurance limit [Pa] (0 = none)"), "mean_correction": st("none (default), goodman, gerber, soderberg or morrow"), "psd_segments": int("Welch segments for the spectral methods (default 8)"), "f_min": nu("lower band limit [Hz]"), "f_max": nu("upper band limit [Hz]"), "z_allow": nu("Steinberg allowable amplitude Z [signal unit * scale] (default 1e-3)"), "n_ref": nu("Steinberg reference cycles (default 2e7)"), "steinberg_b": nu("Steinberg exponent (default 6.4)"), "natural_frequency": nu("Steinberg natural frequency [Hz]")}), &["channel"])),
        t("map_field", Files, "Map nodal fields between two non-matching volume meshes (.vtu from export_results, or .msh/.inp/.vtk): nearest | consistent (shape-function, exact for linear fields) | conservative_l2 | conservative_lumped (exact tet-tet supermesh; integral conserved to round-off) | rbf (Wendland C2 + linear polynomial). Reports integrals before/after, conservation error, uncovered volumes; optional output .vtu on the target mesh.",
            obj(json!({"source": st("source .vtu (mesh with point data)"), "target": st("target mesh file"), "field": st("field to map (default: all scalar and vector point arrays)"), "method": st("nearest | consistent | conservative_l2 (default) | conservative_lumped | rbf"), "rbf_radius": nu("RBF support radius [m]"), "output": st("write the mapped fields on the target mesh to this .vtu")}), &["source", "target"])),
        t("field_calculator", Files, "Evaluate an expression over the fields of a .vtu (scalar, vector, tensor point arrays; cell arrays averaged to nodes): + - * / ^, grad, div, curl, laplacian, mag, dot, cross, u.x, T.xy, trace, det, sym, dev, i1..i3, vonmises, eig1..3, qcrit, lambda2, constants pi, x, y, z. Returns statistics; optional output .vtu.",
            obj(json!({"path": st(".vtu file"), "expression": st("e.g. mag(curl(u)) or qcrit(grad(u))"), "name": st("result name (default result)"), "output": st("write all fields plus the result to this .vtu")}), &["path", "expression"])),
        t("vortex_cores", Files, "Q-criterion and lambda-2 vortex identification. From a .vtu with a velocity vector (exact per-tet gradients, mode elements | nodes) or, with source 'cfd', from the 3D volume frame of a CFD domain of the last results (solid cells ignored). Returns Q and lambda-2 ranges, vorticity, core volume and fraction.",
            obj(json!({"path": st(".vtu file (omit for source cfd)"), "source": st("'cfd' to use the last run's CFD volume output"), "case": int("case index (cfd)"), "domain": st("CFD domain name filter"), "frame": int("CFD frame (default last with a volume)"), "velocity": st("vector array name (default velocity | u | U | vel)"), "mode": st("elements (default) | nodes"), "q_threshold": nu("core threshold [1/s^2]"), "q_fraction": nu("threshold as fraction of max Q"), "output": st("write Q, lambda2, vorticity, vortex_core to this .vtu")}), &[])),
        t("probe_line", ReadOnly, "Sample a scalar field (or a vector component such as u.y) of a .vtu along a line; with exact (default) also the exact piecewise-linear line integral through the mesh.",
            obj(json!({"path": st(".vtu file"), "field": st("array name or u.x"), "start": json!({"type": "array", "items": {"type": "number"}, "description": "[x, y, z] m"}), "end": json!({"type": "array", "items": {"type": "number"}, "description": "[x, y, z] m"}), "n": int("samples (default 50, max 2000)"), "exact": bo("also the exact line integral (default true)")}), &["path", "field", "start", "end"])),
        t("diff_cases", Files, "Difference of the fields of two .vtu cases on the mesh of A (B is mapped first if its mesh differs; identical meshes give an exact node-wise difference). Reports L1, L2, Linf, relative L2 and the location of the maximum per field.",
            obj(json!({"a": st("case A .vtu"), "b": st("case B .vtu"), "field": st("field (default: all common scalars)"), "method": st("mapping when the meshes differ (default consistent)"), "output": st("write <field>_diff on the mesh of A to this .vtu")}), &["a", "b"])),
        t("get_mag_field_summary", ReadOnly, "Structured JSON magnetics summary of the last run: peak |B|, stored energy / co-energy, winding flux linkages and inductances, core / eddy / copper losses, electromagnetic forces and torques, permanent-magnet demagnetization margins, 0D reluctance branch operating points, harmonic MQS spectrum peaks, and per-region field statistics (2D planar, axisymmetric, and 3D domains).",
            obj(json!({"case": int("case index (default: all cases with magnetics results)"), "domain": st("optional substring filter on domain / component name"), "frame": int("optional frame index (default: last frame)")}), &[])),
        t("list_examples", ReadOnly, leak(format!("Search the built-in example models, which are grouped by physics ({}; an example belongs to every physics it simulates) and then by problem type (topic). Without a query or physics lists the groups and topics; with a query (words matched against id, name, topic, physics, dimension, Chrono demo) and/or a physics filter lists matching examples. Filter by complexity (simple, intermediate, advanced, flagship) and dim (0D, 1D, 2D, 3D).", physics_words())),
            obj(json!({"query": st("search words"), "physics": st(&format!("only examples of this physics: {}", physics_words())), "limit": int("most results (default 25)"), "complexity": st("only examples of this complexity: simple | intermediate | advanced | flagship"), "dim": st("only examples with this model dimension: 0D | 1D | 2D | 3D (an example may have several, e.g. 0D+3D)")}), &[])),
        t("load_example", Replaces, "Open a built-in example model (replaces the open model; the app can undo it).", obj(json!({"name": st("example id, number or part of its name (list_examples)")}), &["name"])),
        t("new_model", Replaces, "Start an empty model.", obj(json!({"name": st("model name")}), &[])),
        t("open_model", Files, "Open a model file (.json, .ompr, .vtkhdf, .h5, or .hdf5, with results if it has any); replaces the open model.", obj(json!({"path": st("file path")}), &["path"])),
        t("save_model", Files, "Save the model to a .json file, or to a compressed HDF5/VTKHDF .ompr file together with the last results (with_results).", obj(json!({"path": st("file path (default: the file the model came from)"), "with_results": bo("store the results too (.ompr)")}), &[])),
        t("export_results", Files, "Export simulation results or circuit netlists directly to disk in scientific / EDA / 3D formats without truncation: CSV time-series / curves / spectra ('csv'), VTK UnstructuredGrid for ParaView / PyVista ('vtu'), compressed VTKHDF 2.1 HDF5 ('hdf5' / 'vtkhdf', .vtkhdf/.h5/.hdf5), Touchstone v1.1 RF/SI/PI network parameters ('touchstone', .s1p/.s2p), standard SPICE3 netlist ('spice', .cir; does not require running the study first), binary glTF 2.0 3D scene ('glb', .glb; KHR transmission / IOR / emissive strength and textures of the component materials), self-contained offline WebGL2 HTML 3D viewer ('html3d', .html), or animated OpenUSD text scene for Omniverse / Blender / Houdini ('usda', .usda; time-sampled meshes, UsdPreviewSurface materials, camera; also works for a model without results). Texture files of 'glb' / 'usda' must lie inside the model's folder.",
            obj(json!({
                "path": st("destination file path (extension .csv, .vtu, .pvd, .vtkhdf, .h5, .hdf5, .s1p, .s2p, .cir, .glb, .html, or .usda)"),
                "format": st("export format: 'csv', 'vtu', 'hdf5', 'touchstone', 'spice', 'glb', 'html3d', or 'usda' (optional: inferred from path extension)"),
                "case": int("case index (CSV default: all cases; VTU / Touchstone / SPICE / GLB / HTML3D default: 0)"),
                "channels": json!({"type": "array", "items": {"type": "string"}, "description": "CSV: optional channel/curve/spectrum name filters"}),
                "source": st("VTU: spatial field source ('auto', 'fe', 'mag3d', 'mag2d', 'cfd', 'field', 'pde' = pde_field_2d)"),
                "frame": int("VTU / GLB / HTML3D: frame or frequency index (default: last frame, or 0 for complex fields)"),
                "domain": st("VTU: optional component / domain name filter"),
                "all_frames": bo("VTU: export all frames as <stem>_NNNN.vtu plus a ParaView .pvd collection (default false)"),
                "z0": nu("Touchstone: reference impedance Z0 in Ohms (default 50)"),
                "param": st("Touchstone: network parameter kind ('S', 'Z', or 'Y', default 'S')"),
                "ts_format": st("Touchstone: complex data format ('RI', 'MA', or 'DB', default 'RI')"),
                "freq_unit": st("Touchstone: frequency unit ('HZ', 'KHZ', 'MHZ', or 'GHZ', default 'HZ')"),
                "ports": int("Touchstone: 1 (.s1p) or 2 (.s2p) (default: inferred from extension or probes)"),
                "probe": st("Touchstone: Port 1 impedance probe or response channel name"),
                "port2_probe": st("Touchstone: Port 2 impedance probe name (2-port mode)"),
                "s21_channel": st("Touchstone: forward transfer channel for S21 (2-port mode)"),
                "ref_channel": st("Touchstone: reference denominator channel so H = out / ref"),
                "reciprocal": bo("Touchstone: assume S12 = S21 in 2-port mode (default false)"),
                "include_analysis": bo("SPICE: emit .OP/.TRAN/.AC/.DC study directive (default true)"),
                "include_node_map": bo("SPICE: emit node-connectivity header comments (default true)"),
                "animate": bo("GLB / HTML3D: embed morph-target keyframe animation across frames (default false)"),
                "max_frames": int("GLB / HTML3D: maximum animation frames when animate=true (default 24)"),
                "frames": json!({"type": ["string", "integer", "object"], "description": "USDA: 'all' (default), 'last', a frame index, or {first, last, step} (indices, inclusive)"}),
                "camera": json!({"description": "USDA: the camera of the scene, as render_view: 'fit' (default), or an object {eye, target, up, fov, ortho}"}),
                "width": int("USDA: image width [px] that gives the aspect of the camera (default 1600)"),
                "height": int("USDA: image height [px] (default 900)"),
                "fps": nu("USDA: time codes per second (default: from the frame times, else 24)"),
                "lights": bo("USDA: write a dome and a distant light (default true)"),
                "displacement_scale": nu("GLB / HTML3D: deformation amplification factor (default 1.0)"),
                "colormap": st("GLB / HTML3D: scalar field colormap ('default', 'turbo', 'viridis', 'diverging', 'phase', 'coolwarm', 'plasma')"),
                "viewer_mode": st("HTML3D: 'interactive' (default: Three.js + lazy MuTracer ray tracing + offline fallback), 'raytraced' (auto-start MuTracer), or 'offline' (zero-CDN glTF WebGL2)"),
                "initial_field": st("HTML3D: optional initial scalar field key to activate on load"),
                "title": st("HTML3D: optional viewer page title (default: project name)")
            }), &["path"])),
        t("export_fmu", Files, "Write the open model as a Co-Simulation FMU (a .fmu file, FMI 2.0 or 3.0) that other tools can import: the live controls of the model (actuators, sources, heat sources, set-points, ...: the inputs of the real-time mode) become input variables, its result channels ('Component | channel', as in get_results) become outputs, and its case parameters become parameters (a drop-down case parameter becomes a String parameter). The FMU advances the model by the study step of the transient study per internal step; communication steps must be multiples of it. The model must have a Transient study. The FMU also needs the omp-fmu shared library (cargo build --release -p omp-fmu, or OMP_FMU_LIB): without it the file holds the description and resources only, and the result says so.",
            obj(json!({
                "path": st("destination file, ending in .fmu (the folder must exist)"),
                "version": json!({"type": ["string", "integer"], "description": "FMI version: 2 or 3 (default 2)"}),
                "case": int("case of the model to export (default 0): its case-parameter values are the start values of the FMU's parameters"),
                "inputs": json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "live controls to expose as inputs, named 'Component | label' as in the real-time mode (default: all). A list, or one text with ';' between the names"}),
                "outputs": json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "result channels to expose as outputs, named 'Component | channel' (default: all, at most 1000). A list, or one text with ';' between the names"}),
                "params": json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "case parameters to expose as parameters (default: all; an empty list exposes none)"}),
                "model_identifier": st("modelIdentifier = the file name of the library inside the FMU (default: the model name made of letters, digits and _)")
            }), &["path"])),
        t("list_geometries", ReadOnly, "List every shared GeometryAsset in the model (id, name, dimension, feature summary, regions, interfaces, meshing settings, and which components bind each asset). Use get_geometry for all features, selector details, and node IDs.",
            obj(json!({}), &[])),
        t("get_geometry", ReadOnly, "Inspect a GeometryAsset in full: every feature (#id, op, name, enabled, region, parameters), regions, interfaces (selectors and node overrides), MeshSpec, bound components, and optional mesh node IDs and [x, y, z] m coordinates (with optional near/radius spatial filter for add_nodes/remove_nodes).",
            obj(json!({
                "asset": geom_ref("geometry asset id or name (list_geometries)"),
                "include_nodes": bo("include mesh node IDs and [x, y, z] m coordinates (default false; automatically true when 'near' is given)"),
                "near": json!({"type": "array", "items": {"type": "number"}, "description": "optional [x, y, z] m point to filter/sort mesh nodes by distance"}),
                "radius": nu("optional radius [m] around 'near' to filter nodes"),
                "max_nodes": int("maximum mesh nodes to return when include_nodes or near is given (default 50, max 200)"),
                "case": int("case index for evaluating parametric preview/mesh (default 0)")
            }), &["asset"])),
        t("create_geometry", Edits, "Create a 1D, 2D, or 3D GeometryAsset (empty or from a parametric preset primitive, or with embedded_b64 import bytes) and return its asset_id. For file-path imports from disk, use import_geometry.",
            obj(json!({
                "name": st("unique asset name (default: generated)"),
                "dim": st("1D | 2D | 3D (default: inferred from preset, else 3D)"),
                "preset": st("optional initial shape: 3D (Box, Sphere, Cylinder, Cone, Torus, Ellipsoid), 2D (Rect, Circle, Ellipse, Polygon, RegularPolygon, AirfoilNaca), 1D (Line, Arc, Polyline, Helix, Spline)"),
                "params": json!({"type": "object", "description": "optional preset fields (numbers, unit strings like '20 mm', or '[param]' expressions). 3D: Box {center [m], size [m], rot_deg [deg]}, Sphere {center [m], radius [m]}, Cylinder {a [m], b [m], radius [m]}, Cone {a [m], b [m], ra [m], rb [m]}, Torus {center [m], axis, major [m], minor [m]}, Ellipsoid {center [m], semi [m]}. 2D: Rect {center [m], size [m], angle_deg [deg]}, Circle {center [m], radius [m]}, Ellipse {center [m], semi [m], angle_deg [deg]}, Polygon {pts [[x,y] m]}, RegularPolygon {center [m], radius [m], sides, angle_deg [deg]}, AirfoilNaca {code, chord [m], origin [m], angle_deg [deg], n_pts}. 1D: Line {a [m], b [m]}, Arc {center [m], start [m], axis, angle_deg [deg]}, Polyline {pts [[x,y,z] m], closed}, Helix {center [m], axis, radius [m], pitch [m], turns}, Spline {ctrl [[x,y,z] m], closed, samples}"}),
                "plane_origin": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane origin [x, y, z] m (default [0, 0, 0])"}),
                "plane_rot": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane Euler angles [rx, ry, rz] deg (default [0, 0, 0])"})
            }), &[])),
        t("import_geometry", Files, "Import a CAD, mesh, or points file from disk into a new GeometryAsset (or append an import feature to an existing asset when 'asset' is given). Supports STEP/IGES/BREP/STL/OBJ (SurfaceImport / ShellMeshImport), volume meshes and FE decks .msh (Gmsh), .inp (Abaqus / CalculiX), .bdf / .nas (Nastran), .dat (Abaqus / generic deck), .node / .ele (TetGen) and .vtk / .vtu (VolumeImport), and .csv (PointsCsv).",
            obj(json!({
                "path": st("file path on disk to import (alias: import_path)"),
                "asset": geom_ref("optional existing geometry asset id or name to append the import feature to (omit to create a new asset)"),
                "apply_deck": bo("Nastran / Abaqus deck: also create the fixed supports and forces of the deck and set the material of the FE part named in 'part'"),
                "part": st("FE part (name or id) the deck is applied to; it is bound to the imported geometry if it has none"),
                "name": st("unique asset name (when creating a new asset) or feature name (when appending to 'asset')"),
                "dim": st("1D | 2D | 3D (for new asset; default inferred from file extension or import_kind)"),
                "import_kind": st("optional import kind override: surface | volume | shell | points"),
                "op": st("boolean op when appending to an existing asset: Union | Subtract | Intersect | Partition (default Union)"),
                "region": st("optional multi-region tag name when appending to an existing asset"),
                "scale": nu("import scale factor (default 1)"),
                "offset": json!({"type": "array", "items": {"type": "number"}, "description": "import offset [x, y, z] m (default [0, 0, 0])"}),
                "crease": nu("import crease angle [deg] (default 30)"),
                "embed": bo("embed the imported bytes as base64 in the model so it is portable without the external file (default false)"),
                "plane_origin": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane origin [x, y, z] m for a new 2D asset (default [0, 0, 0])"}),
                "plane_rot": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane Euler angles [rx, ry, rz] deg for a new 2D asset (default [0, 0, 0])"})
            }), &["path"])),
        t("delete_geometry", Edits, "Delete a GeometryAsset, unbinding any components using it, disabling/clearing Profile references in other assets, and pruning dangling connections.",
            obj(json!({"asset": geom_ref("geometry asset id or name (list_geometries)")}), &["asset"])),
        t("rename_geometry", Edits, "Rename a GeometryAsset (names are unique across project geometries).",
            obj(json!({"asset": geom_ref("geometry asset id or name (list_geometries)"), "name": st("new unique geometry asset name")}), &["asset", "name"])),
        t("duplicate_geometry", Edits, "Deep-clone an existing GeometryAsset with a new unique name and return its asset_id.",
            obj(json!({"asset": geom_ref("geometry asset id or name to clone"), "name": st("optional new name (default: '<source name> Copy' made unique)")}), &["asset"])),
        t("add_geometry_feature", Edits, "Append, update, or remove a GeomFeature on a GeometryAsset (numeric fields support literal values, unit strings like '20 mm', or '[param]' expressions; for file-path imports from disk, use import_geometry) and evaluate preview bounds and mass properties.",
            obj(json!({
                "asset": geom_ref("geometry asset id or name (list_geometries)"),
                "action": st("append | update | remove (default append)"),
                "feature_id": int("feature id (required for update / remove; optional for append)"),
                "name": st("feature name"),
                "enabled": bo("whether feature is enabled (default true)"),
                "op": st("Union | Subtract | Intersect | Partition | Modify (default Union for shapes, Modify for Transform/Fillet/Chamfer, Partition for CompoundPartition)"),
                "region": st("optional multi-region tag name"),
                "shape": json!({"type": "object", "description": "shape/modifier object with 'type' (strictly rejects unknown fields). 1D: Line {a [m], b [m]}, Arc {center [m], start [m], axis, angle_deg [deg]}, Polyline {pts [[x,y,z] m], closed?}, Helix {center [m], axis, radius [m], pitch [m], turns?}, Spline {ctrl [[x,y,z] m], closed?, samples?}, PointsCsv {embedded_b64, path?, sha256?, scale?, offset? [m], crease? [deg]}. 2D: Rect {center [m], size [m], angle_deg? [deg]}, Circle {center [m], radius [m]}, Ellipse {center [m], semi [m], angle_deg? [deg]}, Polygon {pts [[x,y] m]}, RegularPolygon {center [m], radius [m], sides?, angle_deg? [deg]}, AirfoilNaca {code?, chord [m], origin [m], angle_deg? [deg], n_pts?}, Sketch {start [m], segs [{type: Line{to}|Arc{mid,to}|Quad{c,to}|Cubic{c1,c2,to}|Spline{through}}], closed?}, ShellMeshImport {embedded_b64, ...}. 3D: Box {center [m], size [m], rot_deg? [deg]}, Sphere {center [m], radius [m]}, Cylinder {a [m], b [m], radius [m]}, Cone {a [m], b [m], ra [m], rb [m]}, Torus {center [m], axis, major [m], minor [m]}, Ellipsoid {center [m], semi [m]}, Extrude2D {profile ({asset_id, profile?} or {features:[...]}), origin? [m], rot_deg? [deg], dir [m]}, Revolve2D {profile, origin? [m], rot_deg? [deg], axis_origin? [m], axis_dir?, angle_deg? [deg]}, SurfaceImport {embedded_b64, ...}, VolumeImport {embedded_b64, ...}. Modifiers: Transform {translate? [m], rot_deg? [deg], scale?}, Fillet {edge_ids, radius [m]}, Chamfer {edge_ids, dist [m]}, CompoundPartition {targets}"})
            }), &["asset"])),
        t("define_geometry_interface", Edits, "Add, update, or remove a named Face/Line/Point/Volume interface on a GeometryAsset via GeomSelector rules and optional NodeOverride node IDs or spatial points, then synchronize component interfaces.",
            obj(json!({
                "asset": geom_ref("geometry asset id or name (list_geometries)"),
                "name": st("interface name (creates or updates by name)"),
                "remove": bo("remove this named interface (default false)"),
                "entity_kind": st("Face | Line | Point | Volume (default: Face for 3D, Line for 2D, Point for 1D)"),
                "selectors": json!({"type": "array", "items": {"type": "object"}, "description": "list of selector objects with 'type' (strictly rejects unknown fields): Plane {point [m], normal, tol? [m]}, Box {min [m], max [m]}, Sphere {center [m], radius [m]}, Nearest {point [m]}, CadFace {feature?, face}, CadEdge {feature?, edge}, CadVertex {feature?, vertex}, Tangent {seed [m], angle_deg? [deg]}, TangentEdge {seed [m], angle_deg? [deg], crease? [deg]}, Region {name}, All {}"}),
                "selector": json!({"type": "object", "description": "single selector object (same schema as 'selectors' items)"}),
                "surface_only": bo("restrict selection to boundary surface (default true, false for Volume)"),
                "frame_axis": json!({"type": "array", "items": {"type": "number"}, "description": "optional [x, y, z] frame axis direction"}),
                "domain": st("optional default domain: Mech | Heat | Fluid | Acoustic | Electric | Gas | Shaft | Vehicle | Signal | Refrigerant | Valvetrain | Liquid | Duct"),
                "add_nodes": json!({"type": "array", "items": {"type": "integer"}, "description": "optional mesh node IDs to force-include via NodeOverride (inspect IDs with get_geometry)"}),
                "remove_nodes": json!({"type": "array", "items": {"type": "integer"}, "description": "optional mesh node IDs to exclude via NodeOverride"}),
                "add_points": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "optional [[x, y, z], ...] m points snapped to nearest boundary node and added via NodeOverride"}),
                "remove_points": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "optional [[x, y, z], ...] m points snapped to nearest boundary node and excluded via NodeOverride"})
            }), &["asset", "name"])),
        t("mesh_geometry", Edits, "Configure MeshSpec (enabled, shape, preset, size, min_size, growth) on a GeometryAsset and run meshing on a bounded worker thread; defaults shape from bound FE components and rejects mismatched explicit shape; returns node/element counts, MeshQuality metrics, and resolved interface node counts.",
            obj(json!({
                "asset": geom_ref("geometry asset id or name (list_geometries)"),
                "enabled": bo("enable meshing (default true)"),
                "shape": st("element shape: 1D (Seg2, Seg3), 2D (Tri3, Tri6, Quad4, Quad8), 3D (Tet4, Tet10, Hex8, Hex20); defaults from bound FE component if omitted"),
                "preset": st("auto-sizing density preset: very_coarse | coarse | medium | fine | very_fine | custom"),
                "size": nu("target element size [m] (sets preset to custom; cannot be combined with a non-custom 'preset')"),
                "min_size": nu("minimum element size [m]"),
                "growth": nu("mesh size growth rate (>= 1.0)"),
                "auto_refine": bo("automatic curvature/feature refinement and adaptive retry"),
                "crease_angle": nu("surface crease angle [deg]"),
                "ext": json!({"type": "object", "description": "extended mesh options (replaces the stored ones; {} clears them). Keys, all optional: sizing {h_max [m], h_min [m], growth, curvature_angle_deg (one element per this normal angle), crease_deg, proximity_cells (elements across a gap), singular_corners (grade towards re-entrant corners/edges as r^(1-mu/2)), singular_h_tip [m], max_passes} - Tri3/Tet4 meshes, refined by longest-edge bisection; inflation {first_height [m], total_thickness [m], growth, layers, collision_fraction, wall [selectors on the boundary; empty = whole boundary]} - Tri3/Quad4/Tet4/Hex8; vtopo {min_size, groups [[selectors]]}; periodic [{name, src [selectors], dst [selectors], transform {type: Translation, d} or {type: Rotation, point, axis, angle_deg}, tol}]; sweep {profile_asset, path {type: Line, dir} | {type: Revolve, point, axis, angle_deg} | {type: Polyline, pts}, layers, grading}. Selectors: {type: Plane, point, normal, tol}, {type: Box, min, max}, {type: Sphere, center, r}, {type: All}, ..."}),
                "case": int("case index for evaluating parametric dimensions (default 0)"),
                "timeout_s": nu("stop meshing after this many seconds (default 60)")
            }), &["asset"])),
        t("bind_component_geometry", Edits, "Bind a component to a compatible GeometryAsset (validating component kind/dimension, optional region, and optional 2D open profile), synchronize geometry interfaces, prune dangling connections, and return updated interfaces.",
            obj(json!({
                "component": comp_ref("component id or name"),
                "asset": geom_ref("geometry asset id or name (list_geometries)"),
                "region": st("optional multi-region tag name on the asset"),
                "profile": st("optional 2D open profile name on the asset (e.g. 'wall')")
            }), &["component", "asset"])),
        t("get_mag_regions", ReadOnly, "Read Component::mag_regions (inline multi-region JSON) on a magnetic domain component (mag_domain_2d, mag_domain_axi, mag_domain_3d).",
            obj(json!({"component": comp_ref("magnetic domain component id or name")}), &["component"])),
        t("set_mag_regions", Edits, "Write or clear Component::mag_regions (inline multi-region JSON) on a magnetic domain component (mag_domain_2d, mag_domain_axi, mag_domain_3d). Accepts a JSON array of region objects, {\"regions\": [...]}, a JSON string, or null to clear.",
            obj(json!({
                "component": comp_ref("magnetic domain component id or name"),
                "regions": any("JSON array [{\"name\", \"material\", \"features\": [{\"op\": \"Union|Subtract|Intersect\", \"shape\": {...}}], \"sigma\"?, \"j_src\"?, \"pm_dir\"?, \"bh_points\"?, \"use_total_potential\"?}, ...], {\"regions\": [...]}, JSON string, or null to clear")
            }), &["component", "regions"])),
        t("ensure_stdcell", Edits, "Ensure a built-in CMOS standard-cell subassembly definition is loaded into the model (cmos_inv, cmos_nand2, cmos_nor2, cmos_tg, cmos_sram6t, cmos_dff, cmos_ha, cmos_fa), and optionally place an instance on the open level.",
            obj(json!({
                "name": st("built-in standard cell name: cmos_inv | cmos_nand2 | cmos_nor2 | cmos_tg | cmos_sram6t | cmos_dff | cmos_ha | cmos_fa"),
                "place": bo("also place an instance on the open level (default false)"),
                "instance_name": st("instance name when place is true (default: cell name, made unique)"),
                "params": json!({"type": "object", "description": "optional exposed parameter overrides when place is true (e.g. wn, wp, l, tp_lh, tp_hl)"}),
                "x": nu("map x of the placed instance centre"),
                "y": nu("map y of the placed instance centre")
            }), &["name"])),
        // ---- Parametric CAD & Assemblies + Prep ----
        t("cad_create_sketch", Edits, "Create a 2D parametric Sketch2D on a CAD part inside a project AssemblyAsset (creating the assembly/part if needed) with initial entities (point, line, circle, arc, rect, polygon, spline) or imported ASCII DXF.",
            obj(json!({
                "assembly": st("assembly name (optional: defaults to existing single assembly or creates 'Assembly')"),
                "part": st("part id or name (optional: defaults to existing single part or creates 'part_1')"),
                "name": st("sketch name (default: 'Sketch_<id>')"),
                "plane": st("embedding plane: XY | XZ | YZ | Custom (default XY)"),
                "offset": nu("plane offset along normal [m] (default 0)"),
                "origin": json!({"type": "array", "items": {"type": "number"}, "description": "Custom plane origin [x, y, z] [m]"}),
                "x_axis": json!({"type": "array", "items": {"type": "number"}, "description": "Custom plane local X axis"}),
                "y_axis": json!({"type": "array", "items": {"type": "number"}, "description": "Custom plane local Y axis"}),
                "params": json!({"type": "object", "description": "optional initial named sketch parameters {name: value}"}),
                "entities": json!({"type": "array", "items": {"type": "object"}, "description": "initial 2D entities: {type: 'point'|'line'|'circle'|'arc'|'rect'|'polygon'|'spline', construction?: bool, ...} in meters (arc angles in rad or start_deg/end_deg)"}),
                "dxf": st("optional inline ASCII DXF text to import entities from"),
                "dxf_path": st("optional path to an ASCII DXF file on disk")
            }), &[])),
        t("cad_sketch_constraint", Edits, "Add geometric/dimensional constraints (Fixed, Coincident, Horizontal, Vertical, Parallel, Perpendicular, Tangent, Concentric, Equal, Midpoint, Symmetric, Distance, HorizontalDist, VerticalDist, Length, Radius, Diameter, AngleDeg) to a CAD sketch and run the Levenberg-Marquardt solver, returning DOF, status, and residual.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "part": st("part id or name (optional if only one part exists)"),
                "sketch_id": int("sketch id (optional if part has only one sketch)"),
                "params": json!({"type": "object", "description": "optional named sketch parameter updates {name: value} before solving"}),
                "constraints": json!({"type": "array", "items": {"type": "object"}, "description": "constraints to add: [{type: 'Fixed'|'Coincident'|'Horizontal'|'Vertical'|'Parallel'|'Perpendicular'|'Tangent'|'Concentric'|'Equal'|'Midpoint'|'Symmetric'|'Distance'|'HorizontalDist'|'VerticalDist'|'Length'|'Radius'|'Diameter'|'AngleDeg', ...}]"}),
                "constraint": json!({"type": "object", "description": "single constraint object (same schema as constraints items)"}),
                "max_iters": int("maximum LM solver iterations (default 100)"),
                "tol": nu("residual convergence tolerance (default 1e-9)")
            }), &[])),
        t("cad_add_feature", Edits, "Add a 3D parametric CAD feature (Extrude, Revolve, Sweep, Loft, Box, Cylinder, Sphere, Cone, Shell, Fillet, Chamfer, LinearPattern, CircularPattern, Mirror, Hole, Boolean) to a part timeline and evaluate persistent topological faces/edges and exact polyhedral mass properties.",
            obj(json!({
                "assembly": st("assembly name (optional: defaults to existing single assembly or creates 'Assembly')"),
                "part": st("part id or name (optional: defaults to existing single part or creates 'part_1')"),
                "name": st("optional feature name"),
                "kind": st("feature kind: Extrude | Revolve | Sweep | Loft | Box | Cylinder | Sphere | Cone | Shell | Fillet | Chamfer | LinearPattern | CircularPattern | Mirror | Hole | Boolean"),
                "op": st("combination op for generative features: Add | Cut | Intersect | NewBody (default Add if solid exists, else NewBody)"),
                "params": json!({"type": "object", "description": "feature parameters (SI meters, degrees for angles; DimValue fields accept numbers, parameter names, or arithmetic expressions)"}),
                "part_params": json!({"type": "object", "description": "optional part parameter updates {name: value} before evaluating"}),
                "density": nu("density [kg/m³] for mass properties when no material is assigned (default 7850)")
            }), &["kind"])),
        t("cad_import_assembly", Files, "Import a URDF, 3MF, STL, or OBJ file from disk into project.assemblies, returning parts, instances, joints, and assembly bounding box.",
            obj(json!({
                "path": st("path to .urdf, .xml, .3mf, .stl, or .obj file on disk"),
                "name": st("optional override name for the imported assembly"),
                "format": st("optional format override: urdf | 3mf | stl | obj (inferred from file extension)"),
                "fixed": bo("for single-part STL/OBJ imports, mark the placed instance fixed in space (default false)")
            }), &["path"])),
        t("import_robot", Files, "Turnkey unified robot importer for MJCF (.xml/.mjcf), URDF (.urdf), and OpenUSD UsdPhysics (.usda) files: replaces the open model with a validated OMP Project, optionally attaching leaf contact wrench sensors (sensor_contact) and an IK (ctl_ik) or placeholder ONNX/MLP (ctl_onnx) controller.",
            obj(json!({
                "path": st("path to .xml (MJCF), .urdf (URDF), or .usda (UsdPhysics) robot file on disk"),
                "controller": st("optional controller scaffold: none | ik | onnx (default none)"),
                "add_contact_sensors": bo("attach sensor_contact components to leaf colliding bodies (default false)"),
                "model_name": st("optional override name for the imported model")
            }), &["path"])),
        t("cad_define_joint", Edits, "Add or update a kinematic AssemblyJoint (any of the 17 OMP/Chrono joint families plus optional limits and motor) between two part instances (or ground) in a CAD assembly.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "id": st("optional unique joint id (default: generated)"),
                "name": st("optional display name (default: id)"),
                "kind": st("joint kind: Fixed | Revolute | Prismatic | Cylindrical | Spherical | Planar | RevPrismatic | PointOnLine | PointOnPlane | Parallel | Orthogonal | Distance | Universal | Screw | Gear | RackPinion | Generic6Dof"),
                "part_a": st("parent part instance id (omit or pass 'ground'/'world' to attach to world ground)"),
                "part_b": st("child/moving part instance id"),
                "frame_origin": json!({"type": "array", "items": {"type": "number"}, "description": "world-space joint origin [x, y, z] [m] (default [0, 0, 0])"}),
                "axis": json!({"type": "array", "items": {"type": "number"}, "description": "world-space primary joint axis [x, y, z] (default [0, 0, 1])"}),
                "axis_b": json!({"type": "array", "items": {"type": "number"}, "description": "optional secondary axis (Universal shaft B or RackPinion rack direction)"}),
                "distance": nu("Distance joint separation along Z [m]"),
                "pitch": nu("Screw joint thread pitch [m/rev]"),
                "ratio": nu("Gear kinematic ratio omega_A / omega_B"),
                "radius_a": nu("Gear primitive radius A [m]"),
                "radius_b": nu("Gear primitive radius B [m]"),
                "radius": nu("RackPinion pinion pitch radius [m]"),
                "lock_t": json!({"type": "array", "items": {"type": "boolean"}, "description": "Generic6Dof translational lock flags [cx, cy, cz]"}),
                "lock_r": json!({"type": "array", "items": {"type": "boolean"}, "description": "Generic6Dof rotational lock flags [crx, cry, crz]"}),
                "limits": json!({"type": "array", "items": {"type": "number"}, "description": "optional [min, max] limits [rad] (revolute) or [m] (prismatic)"}),
                "motor": json!({"type": "object", "description": "optional joint motor: {kind: 'rotational'|'linear', mode: 'Angle'|'Speed'|'Torque'|'Position'|'Force', value: number}"}),
                "offset_param": st("optional named parameter driving the joint offset")
            }), &["kind", "part_b"])),
        t("cad_migrate_assembly_joints", ReadOnly, "Run the Mate-to-Chrono Migration Wizard on a CAD assembly, returning OMP joint mappings, spatial Grübler-Kutzbach mobility DOF M, over-constraint/free-floating diagnostics, warnings, and auto-fix suggestions.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)")
            }), &[])),
        t("cad_expose_parameter", Edits, "Expose a CAD part or sketch parameter into AssemblyAsset::exposed_params and Project::cases.params (CaseParam) for sweeps, optimization, and UQ.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "part": st("part id or name"),
                "param_name": st("parameter name on the CAD part or one of its sketches"),
                "exposed_name": st("optional case parameter name (default: param_name)"),
                "value": nu("optional parameter value (defaults to existing part/sketch value)"),
                "unit": st("unit text (default: existing unit or 'm')"),
                "min": nu("optional lower bound"),
                "max": nu("optional upper bound")
            }), &["part", "param_name"])),
        t("cad_assign_material", Edits, "Assign a MaterialDef (project material or a library material: built-in preset or installed package) to a CAD part and/or instance, and optionally sync resolved properties to matching project components.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "material": st("material id or name (searches project materials, then the library of built-in presets and installed material packages, e.g. 'steel_s355', 'al_6061_t6', 'ti_6al_4v')"),
                "part": st("CAD part id or name to assign material_id on"),
                "instance": st("optional CAD part instance id to set material_override on"),
                "sync_components": bo("also apply resolved material properties to matching components in the project (default true)"),
                "temperature_k": nu("evaluation temperature [K] for synced properties (default 293.15)")
            }), &["material"])),
        t("cad_convert_to_model", Edits, "Convert a CAD AssemblyAsset in project.assemblies into live OMP body, joint, and motor_* components with exact polyhedral mass/inertia from assigned materials, wired connections, and clean model-map layout.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "default_density": nu("fallback density [kg/m³] for parts without an assigned material (default 7850)"),
                "clear_existing": bo("clear existing project components and connections before converting (default false)"),
                "arrange": bo("run arrange_layout on the model map after conversion (default true)")
            }), &[])),
        t("cad_measure_interference", ReadOnly, "Evaluate all part instances in a CAD assembly and run exact broad-phase AABB + Möller triangle-triangle interference and surface clearance analysis.",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "only_intersecting": bo("return only intersecting pairs (default false)")
            }), &[])),
        t("cad_prep", Edits, "Run CAD simulation-prep operations on a part solid: heal_mesh (vertex welding & watertightness), defeature_solid (small faces/fillets/slivers), extract_midsurface (thin-wall shell), extract_beam_centerline (1D beam PCA + section inertia), or extract_fluid_volume (CFD enclosure / internal cavity).",
            obj(json!({
                "assembly": st("assembly name (optional if only one assembly exists)"),
                "part": st("part id or name"),
                "op": st("prep operation: heal_mesh | defeature_solid | extract_midsurface | extract_beam_centerline | extract_fluid_volume"),
                "weld_tol": nu("heal_mesh: vertex weld tolerance [m] (default 1e-6)"),
                "min_face_area": nu("defeature_solid: minimum face area threshold [m²] (default 1e-6)"),
                "max_fillet_radius": nu("defeature_solid: maximum fillet radius to remove [m] (default 0.002)"),
                "sliver_aspect": nu("defeature_solid: maximum triangle aspect ratio before collapsing (default 20)"),
                "max_thickness": nu("extract_midsurface: maximum wall thickness [m] (default 0.02)"),
                "fluid_mode": st("extract_fluid_volume: enclosure | internal_cavity (default enclosure)"),
                "pad_neg": json!({"type": "array", "items": {"type": "number"}, "description": "extract_fluid_volume (enclosure): negative XYZ padding [m] (default [0.2, 0.2, 0.2])"}),
                "pad_pos": json!({"type": "array", "items": {"type": "number"}, "description": "extract_fluid_volume (enclosure): positive XYZ padding [m] (default [0.5, 0.2, 0.2])"}),
                "cap_faces": json!({"type": "array", "items": {"description": "extract_fluid_volume (internal_cavity): face IDs [{feature_id, tag}] or 'feature_id:tag'"}}),
                "apply": bo("write healed/defeatured/fluid solid back into the assembly (default false)")
            }), &["part", "op"])),
        t("cad_brep_command", Edits, "Execute a parametric B-rep CAD command (solid.box, solid.cylinder, solid.sphere, sketch.create, sketch.rect, sketch.finish, solid.extrude, solid.fillet, solid.chamfer, solid.shell, parameters.add, parameters.change, file.export_step, etc.) on an assembly's embedded B-rep CAD document.",
            obj(json!({
                "assembly": st("assembly name (created if missing)"),
                "command": st("CAD command id (e.g. solid.box, parameters.add, file.export_step)"),
                "params": json!({"type": "object", "description": "JSON parameters object passed to the CAD session"})
            }), &["assembly", "command"])),
        // ---- Unified Materials & Lookup Tables ----
        t("manage_materials", Edits, "Manage unified multiphysics engineering materials: list_builtins (the material library: the built-in presets and the materials of installed material packages), list project materials, add_builtin, add_custom, eval at operating state (T, freq, H, wavelength), or assign_to_component.",
            obj(json!({
                "action": st("list_builtins | list | add_builtin | add_custom | eval | assign_to_component"),
                "id": st("material id or name (for add_builtin, add_custom, eval, assign_to_component)"),
                "name": st("human-readable material name (for add_custom)"),
                "category": st("category filter (list_builtins) or category for add_custom: StructuralAlloy | Polymer | PcbPackaging | OpticalGlass | CoolantFluid | PhaseChange | Magnetic | Semiconductor | Composite | Custom"),
                "query": st("substring search filter for list_builtins / list"),
                "description": st("description for add_custom"),
                "material": json!({"type": "object", "description": "optional full MaterialDef JSON object for add_custom"}),
                "props": json!({"type": "object", "description": "property values/laws for add_custom (SI): rho [kg/m³], youngs/E [Pa], poisson/nu [-], yield_stress [Pa], hardening_modulus [Pa], k_th/k [W/(m·K)], cp [J/(kg·K)], alpha_cte [1/K], emissivity [-], sigma_el [S/m], eps_r [-], tan_delta [-], mu_r [-], br_remanence [T], n_refractive [-], sellmeier [B1,B2,B3,C1,C2,C3], dn_dt [1/K], steinmetz [ks,alpha,beta], curie_temp [K]"}),
                "prop": st("single property name to evaluate for action='eval' (omit to resolve all properties)"),
                "t_k": nu("evaluation temperature [K] (default 293.15)"),
                "t_c": nu("evaluation temperature [°C] (overrides t_k when given)"),
                "freq": nu("evaluation frequency [Hz] (default 0)"),
                "h_field": nu("magnetic field |H| [A/m] (default 0)"),
                "strain": nu("equivalent strain [-] (default 0)"),
                "strain_rate": nu("equivalent strain rate [1/s] (default 0)"),
                "wavelength_nm": nu("optical wavelength [nm] (default 587.5618)"),
                "component": comp_ref("target component id or name for assign_to_component")
            }), &["action"])),
        t("manage_tables", Edits, "Manage first-class 1D/2D/3D engineering lookup tables (TableAsset with Linear, Akima, or monotonic PCHIP cubic interpolation and analytical gradients): list, add_1d, add_2d, import_csv, eval, or from_doe.",
            obj(json!({
                "action": st("list | add_1d | add_2d | import_csv | eval | from_doe"),
                "name": st("unique table name"),
                "description": st("optional table description"),
                "axis_name": st("1D axis name (for add_1d)"),
                "axis_unit": st("1D axis unit (for add_1d)"),
                "coords": json!({"type": "array", "items": {"type": "number"}, "description": "1D breakpoints (add_1d) or evaluation query coordinates [x, ...] (eval)"}),
                "axis0": json!({"type": "object", "description": "2D row axis {name, unit?, coords: [...]}"}),
                "axis1": json!({"type": "object", "description": "2D column axis {name, unit?, coords: [...]}"}),
                "values": json!({"type": "array", "description": "table values (flat row-major numbers, or 2D array of rows for add_2d)"}),
                "value_unit": st("unit of table output values"),
                "interp": st("interpolation scheme: linear | akima | monotonic_cubic (pchip) (default linear)"),
                "extrap": st("extrapolation mode: clamp | linear | error (default clamp)"),
                "csv": st("inline CSV/TSV text (for import_csv)"),
                "path": st("path to CSV/TSV file on disk (for import_csv)"),
                "csv_mode": st("import_csv mode: 1d | 2d_grid | scattered (default 1d)"),
                "x_col": int("import_csv (1d): x column index (default 0)"),
                "y_col": int("import_csv (1d): y column index (default 1)"),
                "axis_cols": json!({"type": "array", "items": {"type": "integer"}, "description": "import_csv (scattered): 1..=3 axis column indices"}),
                "val_col": int("import_csv (scattered): output value column index"),
                "axis0_name": st("import_csv (2d_grid): row axis name"),
                "axis0_unit": st("import_csv (2d_grid): row axis unit"),
                "axis1_name": st("import_csv (2d_grid): column axis name"),
                "axis1_unit": st("import_csv (2d_grid): column axis unit"),
                "axis_params": json!({"type": "array", "items": {"type": "string"}, "description": "from_doe: 1..=3 CaseSetup parameter names (or custom axis names when samples given)"}),
                "axis_units": json!({"type": "array", "items": {"type": "string"}, "description": "from_doe: optional axis units when explicit samples are provided"}),
                "channel": st("from_doe: result channel or metric selector ('comp | name' or substring) to extract from c.results"),
                "samples": json!({"type": "array", "items": {"type": "object"}, "description": "from_doe: optional explicit [{coords: [...], value: number}] samples"})
            }), &["action"])),
        // ---- Structural Post-Processing & Psychoacoustics ----
        t("post_structural", ReadOnly, "Structural & multiphysics post-processing: linearize_stress (ASME BPVC Sec. VIII Div. 2 membrane/bending/peak), combine_cases (Linear/SRSS/Abs/Min/Max load-case combinations), mac (Modal Assurance Criterion, COMAC, FRAC), clt_laminate (Classical Laminate Theory ABD + Tsai-Wu/Hashin/Puck/MaxStress/MaxStrain first-ply failure), or mesh_expr (derived expression over FE mesh fields).",
            obj(json!({
                "action": st("linearize_stress | combine_cases | mac | clt_laminate | mesh_expr"),
                "p_start": json!({"type": "array", "items": {"type": "number"}, "description": "linearize_stress: SCL start point [x, y, z] [m]"}),
                "p_end": json!({"type": "array", "items": {"type": "number"}, "description": "linearize_stress: SCL end point [x, y, z] [m]"}),
                "n_samples": int("linearize_stress: number of integration samples along SCL (default 51)"),
                "stress_samples": json!({"type": "array", "description": "linearize_stress: array of 6-component Voigt stress tensors [[sxx, syy, szz, txy, tyz, txz], ...] [Pa] evenly spaced along SCL"}),
                "stress_exprs": json!({"type": "object", "description": "linearize_stress: analytic Voigt component expressions {sxx?, syy?, szz?, txy?, tyz?, txz?} [Pa] of x, y, z, s, xi, t"}),
                "cases": json!({"type": "array", "items": {"type": "object"}, "description": "combine_cases: [{case: int, factor: number}, ...] referencing stored CaseResults"}),
                "rule": st("combine_cases: linear | srss | abs | min | max (default linear)"),
                "case_a": int("mac: first CaseResult index containing modal shapes"),
                "case_b": int("mac: second CaseResult index (default: case_a for auto-MAC)"),
                "modes_a": json!({"type": "array", "description": "mac: explicit mode shape vectors [[v0, v1, ...], ...]"}),
                "modes_b": json!({"type": "array", "description": "mac: second explicit mode shape set (default: modes_a)"}),
                "comac_pairs": json!({"type": "array", "description": "mac: optional matched mode index pairs [[ia, ib], ...] for COMAC"}),
                "frf_a": json!({"type": "array", "description": "mac: optional complex FRF vector [[re, im], ...] for FRAC"}),
                "frf_b": json!({"type": "array", "description": "mac: second complex FRF vector [[re, im], ...] for FRAC"}),
                "stackup": st("clt_laminate: composite layup notation, e.g. '[0/45/-45/90]s' or '[0/90]2s'"),
                "ply_thickness": nu("clt_laminate: single ply thickness [m] (default 0.000125)"),
                "material": any("clt_laminate: preset name ('carbon_epoxy', 'e_glass', 'nafems_r0031') or custom PlyMaterial object {name, e1, e2, g12, g13, g23, nu12, rho, xt, xc, yt, yc, s12}"),
                "n_force": json!({"type": "array", "items": {"type": "number"}, "description": "clt_laminate: in-plane force resultants [Nx, Ny, Nxy] [N/m] (default [0, 0, 0])"}),
                "m_moment": json!({"type": "array", "items": {"type": "number"}, "description": "clt_laminate: bending/twisting moments [Mx, My, Mxy] [N·m/m] (default [0, 0, 0])"}),
                "criterion": st("clt_laminate: FPF criterion: tsai_wu | hashin | puck | max_stress | max_strain (default tsai_wu)"),
                "expression": st("mesh_expr: derived field expression (e.g. 'sqrt(sxx^2 + syy^2 - sxx*syy + 3*txy^2) / 250e6' or 'umag * 1000')"),
                "fields": json!({"type": "object", "description": "mesh_expr: optional explicit map {field_name: [f64, ...]} (omit to extract x, y, z, ux, uy, uz, umag, field, vm_stress from stored CaseResult)"}),
                "case": int("mesh_expr: CaseResult index when extracting mesh fields from results (default 0)"),
                "frame": int("mesh_expr: snapshot frame index (default: last frame)")
            }), &["action"])),
        t("analyze_psychoacoustics", ReadOnly, "Compute Zwicker loudness (method of ISO 532-1; sone/phon), DIN 45692 sharpness (acum), Daniel & Weber roughness (asper), Fastl & Zwicker fluctuation strength (vacil), ECMA-74 / tonal audibility / Aures tonality, A/C/Z-weighted SPL, optional EPNL, tachometric order tracking, H1/H2 FRF, or binaural HRTF stereo WAV export on an acoustic result channel.",
            obj(json!({
                "case": int("case result index (default 0)"),
                "channel": st("optional audio track or channel selector ('comp | name' or substring; defaults to first acoustic track or Pa channel)"),
                "field": st("ISO 532-1 acoustic field incidence: free | diffuse (default free)"),
                "time_varying": bo("also compute ISO 532-1 time-varying loudness N5, N50, N_max (default false)"),
                "epnl": bo("also compute EPNL [EPNdB] following 14 CFR Part 36 Appendix A (default false)"),
                "rpm_channel": st("optional shaft speed channel selector for tachometric order tracking"),
                "orders": json!({"type": "array", "items": {"type": "number"}, "description": "orders to extract when rpm_channel is provided (default [1, 2, 4, 6])"}),
                "frf_input_channel": st("optional input channel selector for Welch H1/H2 FRF and coherence"),
                "wav_out": st("optional destination .wav path to render binaural KEMAR HRTF stereo audio"),
                "source_pos": json!({"type": "array", "items": {"type": "number"}, "description": "binaural WAV: initial 3D source position [x, y, z] [m] (default [2, 0, 0])"}),
                "source_vel": json!({"type": "array", "items": {"type": "number"}, "description": "binaural WAV: 3D source velocity [vx, vy, vz] [m/s] (default [0, 0, 0])"}),
                "listener_pos": json!({"type": "array", "items": {"type": "number"}, "description": "binaural WAV: 3D listener position [x, y, z] [m] (default [0, 0, 0])"})
            }), &[])),
    ];
    // subassemblies (groups of components with exposed ports and parameters)
    v.extend(super::sub::defs());
    // design-space optimization, surrogates, and Monte Carlo UQ
    v.extend(super::opt::defs());
    // measurement import, calibration bench, efficiency maps, drive cycles, report templates
    v.extend(super::daq::defs());
    // figures: still images and animations of the model or its results
    v.extend(super::render::defs());
    // spec-to-verified-model synthesis, ROMs, evidence packs, packages, remote workers
    v.extend(super::e8::defs());
    // fast-loop PCB layout and 2.5D/3D chiplet packaging physics evaluation and optimization
    v.extend(super::pcb::defs());
    // durable agent traces: plans, decisions, problems, engineer corrections, search & export
    v.extend(super::trace::defs());
    v.extend(super::topopt::defs());
    v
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
        if a.get(r).is_none_or(|v| v.is_null()) {
            return Err(format!("{}: missing required argument '{r}'", def.name));
        }
    }
    for (k, v) in a {
        let Some(p) = props.get(k) else {
            if def.name == "create_geometry" && matches!(k.as_str(), "import_path" | "import_kind") {
                return Err("create_geometry does not read files from disk; use import_geometry instead".into());
            }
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
    const LINK_RENAMED: [(&str, &str); 6] = [("port_a", "interface_a"), ("port_b", "interface_b"), ("connect_port", "connect_interface"), ("port", "interface"), ("pts", "points"), ("bend_points", "points")];
    // (tool, former name, name)
    const TOOL_RENAMED: [(&str, &str, &str); 19] = [
        ("update_case", "index", "case"),
        ("remove_case", "index", "case"),
        ("run_study", "channels", "query"),
        ("import_geometry", "import_path", "path"),
        ("get_geometry", "asset_id", "asset"),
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
    let canon = canonical_tool_name(tool);
    let own: Vec<(&str, &str)> = TOOL_RENAMED.iter().filter(|(t, _, _)| *t == canon).map(|(_, old, new)| (*old, *new)).collect();
    if let Some(o) = args.as_object_mut() {
        rename(o, &RENAMED);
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
    let def = tool_def(name).ok_or_else(|| format!("unknown tool '{raw_name}'; tools: {}", tool_defs().iter().map(|d| d.name).collect::<Vec<_>>().join(", ")))?;
    let mut args = if args.is_null() { json!({}) } else { args.clone() };
    if let Json::String(s) = &args
        && let Some(obj) = parse_json_str(s, |v| v.is_object())
    {
        args = obj;
    }
    let mut args = former_names(name, args);
    coerce_args(&def.schema, &mut args);
    let args = former_names(name, args);
    check_args(def, &args)?;
    let started = std::time::Instant::now();
    let out = match name {
        "run_study" => run_study(acc, &args, cancel),
        "export_fmu" => export_fmu(acc, &args),
        "mesh_geometry" => geom_tools::mesh_geometry(acc, &args, cancel),
        "run_doe" => super::opt::run_doe(acc, &args, cancel),
        "run_optimization" => super::opt::run_optimization(acc, &args, cancel),
        "run_monte_carlo" => super::opt::run_monte_carlo(acc, &args, cancel),
        "run_reliability" => super::opt::run_reliability(acc, &args, cancel),
        "run_mop" => super::opt::run_mop(acc, &args, cancel),
        "train_surrogate" => super::opt::train_surrogate(acc, &args, cancel),
        "screen_surrogate" => super::opt::screen_surrogate(acc, &args, cancel),
        "promote_and_verify" => super::opt::promote_and_verify(acc, &args, cancel),
        "calibrate_model" => super::daq::calibrate_model(acc, &args, cancel),
        "render_view" => super::render::render_view(acc, &args, cancel),
        "render_animation" => super::render::render_animation(acc, &args, cancel),
        "validate_spec" | "synthesize_from_spec" | "train_rom" | "predict_rom" | "train_field_rom" | "save_rom" | "export_rom" | "attest_model" | "pkg_search" | "pkg_install" | "run_on_workers" => {
            super::e8::call(acc, name, &args, cancel).unwrap_or_else(|| Err(format!("tool '{name}' is not implemented")))
        }
        "trace_plan" | "trace_log" | "trace_search" | "trace_get" | "trace_export" => {
            super::trace::call(acc, name, &args).unwrap_or_else(|| Err(format!("tool '{name}' is not implemented")))
        }
        "define_implicit_geometry" | "check_implicit_dfm" | "run_topopt_workflow" | "export_implicit_cad" => {
            super::topopt::call(acc, name, &args, cancel).unwrap_or_else(|| Err(format!("tool '{name}' is not implemented")))
        }
        _ => {
            let (n, a) = (name.to_string(), args.clone());
            let effect = def.effect;
            acc.edit(name, Box::new(move |c| edit_tool(c, &n, &a, effect).map(Json::String))).map(|j| j.as_str().unwrap_or("").to_string())
        }
    };
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let clipped = out.map(|s| clip(&s, MAX_OUT)).map_err(|e| clip(&e, 3000));
    if !name.starts_with("trace_")
        && let Some(tid) = super::trace::active_trace_id()
    {
        let is_run_tool = matches!(
            name,
            "run_study" | "run_doe" | "run_optimization" | "run_monte_carlo" | "run_reliability" | "run_mop" | "synthesize_from_spec" | "attest_model" | "calibrate_model" | "run_topopt_workflow"
        );
        let want_snap = is_run_tool || matches!(def.effect, Effect::Edits | Effect::Replaces | Effect::Runs) || matches!(name, "save_model" | "open_model" | "load_example" | "new_model");
        let (post_snap, run_info) = if want_snap {
            if is_run_tool {
                if let Some((snap, case_count)) = super::trace::capture_snapshot_and_cases(acc) {
                    let (status, summary_text) = match &clipped {
                        Ok(t) => {
                            let failed = t.contains(": FAILED") || t.contains("FAILED in ");
                            let st = if failed { "failed" } else { "ok" };
                            let brief: String = t.lines().map(str::trim).filter(|l| !l.is_empty()).take(3).collect::<Vec<_>>().join(" | ");
                            (st.to_string(), clip(&brief, 240))
                        }
                        Err(e) => ("failed".to_string(), clip(e, 240)),
                    };
                    let ts = crate::attest::utc_string(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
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
        library::Domain::Duct => "duct",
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
        "move_component" => move_component(c.project, a),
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
        "set_connection_points" => set_connection_points(c.project, a),
        "set_study" => set_study(c.project, a),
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
            let len = c.project.cases.params.len() + c.project.cases.choice_params.len();
            c.project.cases.params.retain(|p| p.name != n);
            c.project.cases.choice_params.retain(|p| p.name != n);
            if c.project.cases.params.len() + c.project.cases.choice_params.len() == len {
                Err(format!("no case parameter '{n}'"))
            } else {
                Ok(format!("removed case parameter {n}"))
            }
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
        "arrange_layout" => arrange_layout_tool(c.project),
        "validate_model" => Ok(validate_text(c.project)),
        "get_results" => get_results(c, a),
        "fatigue_analysis" => fatigue_analysis(c, a),
        "map_field" => crate::post3d::tools::map_field(a),
        "field_calculator" => crate::post3d::tools::field_calculator(a),
        "probe_line" => crate::post3d::tools::probe_line_tool(a),
        "diff_cases" => crate::post3d::tools::diff_cases(a),
        "vortex_cores" if s_arg(a, "source") == Some("cfd") => {
            let case = u_arg(a, "case")?;
            c.results.iter().find(|r| case.is_none_or(|i| r.case == i)).ok_or_else(|| "no results yet; run_study first".to_string()).and_then(|r| crate::post3d::tools::cfd_vortex_cores(r, a))
        }
        "vortex_cores" => crate::post3d::tools::vortex_cores(a),
        "get_mag_field_summary" => get_mag_field_summary(c, a),
        "list_examples" => list_examples(a),
        "load_example" => load_example(c, a),
        "new_model" => {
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
        "open_model" => open_model(c, a),
        "save_model" => save_model(c, a),
        "export_results" => export_results(c, a),
        "list_geometries" => Ok(geom_tools::list_geometries(c.project)),
        "get_geometry" => geom_tools::get_geometry(c.project, a),
        "create_geometry" => geom_tools::create_geometry(c.project, a),
        "import_geometry" => geom_tools::import_geometry(c.project, a),
        "delete_geometry" => geom_tools::delete_geometry(c.project, a),
        "rename_geometry" => geom_tools::rename_geometry(c.project, a),
        "duplicate_geometry" => geom_tools::duplicate_geometry(c.project, a),
        "add_geometry_feature" | "add_geom_feature" => geom_tools::add_geometry_feature(c.project, a),
        "define_geometry_interface" | "define_geom_interface" => geom_tools::define_geometry_interface(c.project, a),
        "bind_component_geometry" => geom_tools::bind_component_geometry(c.project, a),
        "get_mag_regions" => get_mag_regions(c.project, a),
        "set_mag_regions" => set_mag_regions(c.project, a),
        "ensure_stdcell" => ensure_stdcell_tool(c.project, a),
        "cad_create_sketch" => cad_tools::cad_create_sketch(c.project, a),
        "cad_sketch_constraint" => cad_tools::cad_sketch_constraint(c.project, a),
        "cad_add_feature" => cad_tools::cad_add_feature(c.project, a),
        "cad_import_assembly" => cad_tools::cad_import_assembly(c.project, a),
        "import_robot" => {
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
        "cad_define_joint" => cad_tools::cad_define_joint(c.project, a),
        "cad_migrate_assembly_joints" => cad_tools::cad_migrate_assembly_joints(c.project, a),
        "cad_expose_parameter" => cad_tools::cad_expose_parameter(c.project, a),
        "cad_assign_material" => cad_tools::cad_assign_material(c.project, a),
        "cad_convert_to_model" => cad_tools::cad_convert_to_model(c.project, a),
        "cad_measure_interference" => cad_tools::cad_measure_interference(c.project, a),
        "cad_prep" => cad_tools::cad_prep(c.project, a),
        "cad_brep_command" => cad_tools::cad_brep_command(c.project, a),
        "manage_materials" => mat_tools::manage_materials(c.project, a),
        "manage_tables" => mat_tools::manage_tables(c, a),
        "post_structural" => post_tools::post_structural(c, a),
        "analyze_psychoacoustics" => post_tools::analyze_psychoacoustics(c, a),
        other => match super::sub::call(c, other, a)
            .or_else(|| super::opt::call(c, other, a))
            .or_else(|| super::daq::call(c, other, a))
            .or_else(|| super::pcb::call(c, other, a))
        {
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
    if d.kind.starts_with("fe_") {
        s += "(finite element parts also get one owner interface per geometry interface on their bound GeometryAsset; use get_geometry / create_geometry / import_geometry / add_geometry_feature / define_geometry_interface / mesh_geometry / bind_component_geometry)\n";
    } else if is_mag_domain(d.kind) {
        s += "(bind a multi-region GeometryAsset via bind_component_geometry or author inline regions via set_mag_regions / get_mag_regions / 'mag_regions')\n";
    } else if matches!(d.kind, "cfd_liquid" | "cfd_particles") {
        s += "(supports optional 2D/3D GeometryAsset binding via bind_component_geometry when using 'Geometry asset')\n";
    } else if crate::geom::convert::default_asset_for(d.kind).is_some() {
        s += "(places a default GeometryAsset bound to the component; customize with get_geometry / add_geometry_feature / define_geometry_interface / bind_component_geometry)\n";
        if d.kind == "cfd_domain" {
            s += "(free_surface = true adds 'liquid mass' [kg], 'liquid volume' [m³], 'interface cells' [-], and extra field 'fill fraction φ'; supports static/moving rigid cfd_body, wave-maker cfd_inlet, contact_angle, and porous cfd_body; incompatible with thermal, passive_t, species, reactions, gas-jet cfd_inlet, cfd_rotor, fsi_iter > 1, detailed IBM / FE parts, and two-way coupled cfd_particles)\n";
        }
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
        StudyKind::Transient => {
            t += &format!(", t_end={} s, dt={} s, out_dt={} s, {}", fmt_num(s.t_end), fmt_num(s.dt), fmt_num(s.out_dt), s.integrator.name());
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
            t += &format!(", arc-length continuation to load factor {} (first increment {}, at most {} steps)", fmt_num(s.arc_lambda_end), fmt_num(s.arc_dlambda), s.arc_steps)
        }
        StudyKind::Static => t += &format!(", {}", if s.static_nonlinear { "nonlinear" } else { "linear" }),
        StudyKind::Buckling => t += &format!(", {} load factors", s.n_modes),
        StudyKind::Modal => t += &format!(", {} modes{}{}", s.n_modes, if s.damped_modal { ", damped" } else { "" }, if s.modal_preload { ", with static pre-load" } else { "" }),
        StudyKind::Frequency => t += &format!(", {}–{} Hz, {} points{}, loss factor {}", fmt_num(s.f_min), fmt_num(s.f_max), s.n_freq, if s.freq_log { " (log)" } else { "" }, fmt_num(s.loss_factor)),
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
    for cp in &p.cases.choice_params {
        s += &format!("  case choice param {}: {}\n", cp.name, cp.values.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(", "));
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
        s += &format!("  #{} {} [{}]{}{}{}{}\n", comp.id, comp.name, comp.kind, geom_tag, mag_tag, if ch.is_empty() { String::new() } else { format!(" {}", ch.join(", ")) }, if more > 0 { format!(", … +{more}") } else { String::new() });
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
    let [bw, bh] = comp.size.unwrap_or(library::MAP_BOX);
    let mut s = format!("#{} {} [{}] at ({:.0}, {:.0}), size {:.0}x{:.0}\n", comp.id, comp.name, comp.kind, comp.pos[0], comp.pos[1], bw, bh);
    if let Some(r) = &comp.sub {
        s += &format!("instance of the subassembly '{}' (enter_subassembly opens its inside); the attributes are its exposed parameters\n", r.def);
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
            Some(a) => s += &format!("geometry: asset #{} '{}' ({}{})\n", a.id, a.name, geom_tools::dim_label(a.dim), extra),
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
                    return Err(format!("'{}' does not support 'mag_regions' (only mag_domain_2d, mag_domain_axi, mag_domain_3d)", def.kind));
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
            let y = target.and_then(|t| p.comp(t).map(|c| c.pos[1])).filter(|&ty| slot_clear(p, [x as f32, ty])).unwrap_or_else(|| free_slot(p)[1]);
            [x as f32, y]
        }
        (None, Some(y)) => {
            let x = target.and_then(|t| p.comp(t).map(|c| c.pos[0])).filter(|&tx| slot_clear(p, [tx, y as f32])).unwrap_or_else(|| free_slot(p)[0]);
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
    let mut s = format!("added #{id} '{}' [{}]{geom_note}; interfaces: {}", name_of(p, id), def.kind, interfaces_str(&p.interfaces(id)));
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
        let pair = item.as_array().filter(|a| a.len() == 2).ok_or_else(|| format!("points[{i}] must be a [x, y] pair"))?;
        let x = num_of(&pair[0]).filter(|v| v.is_finite()).ok_or_else(|| format!("points[{i}][0] must be a finite number"))?;
        let y = num_of(&pair[1]).filter(|v| v.is_finite()).ok_or_else(|| format!("points[{i}][1] must be a finite number"))?;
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
                return Err(format!("'{}' does not support 'mag_regions' (only mag_domain_2d, mag_domain_axi, mag_domain_3d)", def.kind));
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

fn connect_ids(p: &mut Project, ia: u32, ib: u32, pa: Option<&str>, pb: Option<&str>, pts: Option<Vec<[f32; 2]>>) -> Result<String, String> {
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
        if cn.a.comp == ia && cn.b.comp == ib && pa.as_ref().is_none_or(|q| &cn.a.interface == q) && pb.as_ref().is_none_or(|q| &cn.b.interface == q) {
            hits.push((idx, false));
        } else if cn.a.comp == ib && cn.b.comp == ia && pa.as_ref().is_none_or(|q| &cn.b.interface == q) && pb.as_ref().is_none_or(|q| &cn.a.interface == q) {
            hits.push((idx, true));
        }
    }
    if hits.is_empty() {
        return Err(format!("no connection between '{}' and '{}' matching the given interfaces", name_of(p, ia), name_of(p, ib)));
    }
    if hits.len() > 1 {
        let list: Vec<String> = hits.iter().map(|(i, _)| conn_str(p, &p.connections[*i])).collect();
        return Err(format!("multiple connections between '{}' and '{}'; specify interface_a / interface_b: {}", name_of(p, ia), name_of(p, ib), list.join("; ")));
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

    let rect_map: std::collections::HashMap<u32, BoxR> = p.components.iter().enumerate().map(|(i, c)| (c.id, rects[i])).collect();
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
            if poly.windows(2).any(|w| seg_hits_box(w[0], w[1], rects[j], 1.0) || seg_hits_box(w[0], w[1], labels[j], 0.0)) {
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

fn resolve_comp_name(p: &Project, v: &Json) -> Result<String, String> {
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
        } else {
            return Err("kind must be transient, static, modal, frequency, dc_sweep or buckling".into());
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
        if v < 0.0 || (v != 0.0 && (!v.is_finite() || v < crate::model::MIN_CIRCUIT_STEP)) {
            return Err(format!("'circuit_min_step' must be 0 (automatic) or at least {} s", fmt_num(crate::model::MIN_CIRCUIT_STEP)));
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
            return Err(format!("'circuit_step' must be 0 (automatic) or at least {} s", fmt_num(crate::model::MIN_CIRCUIT_STEP)));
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
    if next.kind == StudyKind::DcSweep && next.dc_sweep.log && (next.dc_sweep.start <= 0.0 || next.dc_sweep.stop <= 0.0) {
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
    let regs: Vec<crate::mag::link::MagInlineRegion> = serde_json::from_value(Json::Array(arr))
        .map_err(|e| format!("invalid mag_regions entry: {e}"))?;
    serde_json::to_string(&regs).map(Some).map_err(|e| e.to_string())
}

fn get_mag_regions(p: &Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let comp = p.comp(id).ok_or("no such component")?;
    if !is_mag_domain(&comp.kind) {
        return Err(format!("{} [{}] has no mag_regions (only mag_domain_2d, mag_domain_axi, mag_domain_3d)", comp.name, comp.kind));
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
        return Err(format!("{} [{}] does not support mag_regions (only mag_domain_2d, mag_domain_axi, mag_domain_3d)", comp.name, comp.kind));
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
        .ok_or_else(|| format!("unknown standard cell '{raw}'; available: {}", crate::circuit::stdcells::STDCELL_NAMES.join(", ")))?;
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
        msg += &format!("; placed instance #{inst_id} '{}' (interfaces: {})", name_of(p, inst_id), interfaces_str(&p.interfaces(inst_id)));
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
        let init = new_vals.as_ref().and_then(|v| v.first().cloned()).or_else(|| opts.first().cloned()).unwrap_or_default();
        if !p.cases.choice_params.iter().any(|x| x.name == name) {
            if p.cases.params.iter().any(|x| x.name == name) {
                return Err(format!("'{name}' is already defined as a numeric case parameter (remove it first to redefine as a choice parameter)"));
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
    let cx_f = match s_arg(a, "complexity").map(str::trim).filter(|c| !c.is_empty()) {
        Some(c) => Some(crate::demos::Complexity::ALL.into_iter().find(|x| x.name().eq_ignore_ascii_case(c)).ok_or("complexity must be simple, intermediate, advanced or flagship")?),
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
        if cx_f.is_some_and(|c| d.complexity != c) || dim_f.as_deref().is_some_and(|x| !d.has_dim(x)) {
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
    *c.opt_result = None;
    *c.mc_result = None;
    c.surrogates.clear();
    c.design_log.clear();
    c.results_changed = true;
    c.opt_mc_changed = true;
    c.replaced = true;
    Ok(format!("loaded example '{}' ({}): {} components, {} connections, {}", d.id, d.name, c.project.components.len(), c.project.connections.len(), study_str(&c.project.study)))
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
    if write && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) && !parent.is_dir() {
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
            format!("; warning: model format v{} is newer than supported format v{}", c.project.format, crate::model::FORMAT)
        } else {
            format!("; {}", migrate_log.join("; "))
        }
    } else if !migrate_log.is_empty() {
        format!("; upgraded {} item(s) from an older version", migrate_log.len())
    } else {
        String::new()
    };
    Ok(format!("opened {}: '{}', {} components, {} connections, {} result case(s){extra_str}{version_note}", path.display(), c.project.name, c.project.components.len(), c.project.connections.len(), c.results.len()))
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
    Ok(format!("saved {}{}", path.display(), if stored.is_empty() { String::new() } else { format!(" with {}", stored.join(", ")) }))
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

fn fatigue_analysis(c: &Ctx, a: &Json) -> Result<String, String> {
    if c.results.is_empty() {
        return Err("no results yet; run_study first".into());
    }
    let r = match u_arg(a, "case")? {
        Some(i) => c.results.iter().find(|r| r.case == i).ok_or_else(|| format!("no results for case {i}; cases with results: {}", c.results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ")))?,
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
    let rs: Vec<&CaseResult> = c
        .results
        .iter()
        .filter(|r| case.is_none_or(|i| r.case == i))
        .collect();
    if rs.is_empty() {
        return Err(format!(
            "no results for case {}; cases with results: {}",
            case.unwrap_or(0),
            c.results
                .iter()
                .map(|r| r.case.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut summaries = Vec::new();
    for r in rs {
        if let Some(s) = crate::mag::link::summarize_case_result(r, domain, frame) {
            summaries.push(s);
        }
    }
    if summaries.is_empty() {
        return Err("no magnetics results found in the last run (no mag_* domains, reluctance networks, or magnetics channels)".into());
    }
    if summaries.len() == 1 {
        serde_json::to_string_pretty(&summaries[0]).map_err(|e| e.to_string())
    } else {
        serde_json::to_string_pretty(&summaries).map_err(|e| e.to_string())
    }
}

fn export_results(c: &Ctx, a: &Json) -> Result<String, String> {
    use crate::export::{
        self, CsvOptions, ExportFormat, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit,
        TouchstoneOptions, TouchstoneParam, VtkOptions, VtkSource,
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
                Some(s) => VtkSource::parse(s)
                    .ok_or_else(|| format!("unknown VTK source '{s}' (use auto, fe, mag3d, mag2d, cfd, field, or pde)"))?,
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
                texture_dir: c.path.as_ref().and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()).map(|d| d.to_path_buf()),
                confine_textures: true,
            };
            if fmt == ExportFormat::Glb {
                export::export_glb(&path, c.results, case, &opts)?
            } else {
                let mode = match s_arg(a, "viewer_mode") {
                    None => crate::html3d::HtmlViewerMode::Interactive,
                    Some(m) => crate::html3d::HtmlViewerMode::parse(m).ok_or_else(|| {
                        format!("unknown viewer_mode '{m}' (use interactive, raytraced, or offline)")
                    })?,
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
    Ok(format!(
        "exported {} ({} bytes): {}{extra}",
        summary.path.display(),
        summary.bytes,
        summary.note
    ))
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
                .map(|x| x.as_str().map(|s| s.trim().to_string()).ok_or_else(|| format!("'{k}' must be a list of names")))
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
    let snap = acc.edit("export_fmu", Box::new(|c| serde_json::to_value(&*crate::subassembly::rooted(c.project)).map_err(|e| e.to_string())))?;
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
    s += &format!("inputs ({}): {}\n", out.spec.inputs.len(), list(out.spec.inputs.iter().map(|i| i.name.as_str()).collect()));
    s += &format!("outputs ({}): {}\n", out.spec.outputs.len(), list(out.spec.outputs.iter().map(|o| o.name.as_str()).collect()));
    s += &format!("parameters ({}): {}\n", out.spec.params.len(), list(out.spec.params.iter().map(|p| p.name.as_str()).collect()));
    for n in &out.notes {
        s += &format!("note: {n}\n");
    }
    Ok(s)
}

// ---------------------------------------------------------------------------------------------
// parametric geometry & meshing tools
// ---------------------------------------------------------------------------------------------

mod geom_tools {
    use super::super::params;
    use super::{Access, arg, b_arg, f_arg, find_arg, interfaces_str, name_of, norm, s_arg, u_arg};
    use crate::fe::{DEFAULT_CREASE_ANGLE, ElemShape, Mesh, Plane, elem_info};
    use crate::geom::eval::{case_env, eval_asset_cached, eval_preview};
    use crate::geom::mesh::{
        ResolvedInterface, compute_mesh_quality, mesh_asset_ready_with_assets,
        mesh_asset_with_assets, mesh_topology_hash, record_node_override, resolve_interfaces,
        resolve_mesh_params,
    };
    use crate::geom::sync::{allowed_geom_dims, prune_dangling_geom_connections};
    use crate::geom::{
        BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef,
        GeomOp, GeomSelector, GeometryAsset, ImportSource, MeshPreset, MeshQuality, MeshSpec,
        NodeOverride, ParamNum, ParamV2, ParamV3, PreviewMesh, RegionTag, v2_num, v3_num,
    };
    use crate::geom2d::Seg;
    use crate::library::{self, Domain};
    use crate::model::{Component, Project, Value, fmt_num};
    use serde_json::{Map, Value as Json};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    pub(super) fn dim_label(d: GeomDim) -> &'static str {
        match d {
            GeomDim::D1 => "1D",
            GeomDim::D2 => "2D",
            GeomDim::D3 => "3D",
        }
    }

    fn parse_dim(s: &str) -> Result<GeomDim, String> {
        match norm(s).as_str() {
            "1d" | "d1" | "1" | "line" | "curve" => Ok(GeomDim::D1),
            "2d" | "d2" | "2" | "shell" | "sketch" | "planar" => Ok(GeomDim::D2),
            "3d" | "d3" | "3" | "solid" => Ok(GeomDim::D3),
            _ => Err(format!("unknown dim '{s}'; use 1D, 2D, or 3D")),
        }
    }

    fn infer_dim_from_preset(preset: &str) -> Option<GeomDim> {
        match norm(preset).as_str() {
            "line" | "arc" | "polyline" | "helix" | "spline" | "pointscsv" | "pointsfile" => Some(GeomDim::D1),
            "rect" | "rectangle" | "circle" | "ellipse" | "polygon" | "regularpolygon" | "regpoly"
            | "airfoil" | "airfoilnaca" | "naca" | "sketch" | "shellmeshimport" | "shellmesh" => Some(GeomDim::D2),
            "box" | "sphere" | "cylinder" | "cone" | "torus" | "ellipsoid" | "extrude" | "extrude2d"
            | "revolve" | "revolve2d" | "surfaceimport" | "surfacemesh" | "volumeimport" | "volumemesh" => Some(GeomDim::D3),
            _ => None,
        }
    }

    fn infer_import_kind(path: &str, dim_hint: Option<GeomDim>, kind_override: Option<&str>) -> Result<(GeomDim, &'static str), String> {
        if let Some(k) = kind_override {
            return match norm(k).as_str() {
                "surface" | "surfaceimport" | "cad" => Ok((GeomDim::D3, "SurfaceImport")),
                "volume" | "volumeimport" | "volumemesh" => Ok((GeomDim::D3, "VolumeImport")),
                "shell" | "shellmesh" | "shellmeshimport" => Ok((GeomDim::D2, "ShellMeshImport")),
                "points" | "pointscsv" | "csv" => Ok((GeomDim::D1, "PointsCsv")),
                _ => Err(format!("unknown import_kind '{k}'; use surface, volume, shell, or points")),
            };
        }
        let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if matches!(ext.as_str(), "msh" | "inp" | "ele" | "node" | "vtk" | "vtu" | "bdf" | "nas" | "dat") {
            return Ok((GeomDim::D3, "VolumeImport"));
        }
        if matches!(ext.as_str(), "csv" | "txt" | "pts") || dim_hint == Some(GeomDim::D1) {
            return Ok((GeomDim::D1, "PointsCsv"));
        }
        if dim_hint == Some(GeomDim::D2) {
            return Ok((GeomDim::D2, "ShellMeshImport"));
        }
        Ok((GeomDim::D3, "SurfaceImport"))
    }

    pub(super) fn find_geometry(p: &Project, v: &Json) -> Result<u32, String> {
        let miss = |what: String| {
            let names: Vec<String> = p.geometries.iter().take(14).map(|g| format!("#{} '{}'", g.id, g.name)).collect();
            format!(
                "no geometry asset {what}; geometries: {}{}",
                if names.is_empty() { "(none)".into() } else { names.join(", ") },
                if p.geometries.len() > 14 { ", …" } else { "" }
            )
        };
        match v {
            Json::Number(n) => {
                let id = n.as_u64().unwrap_or(u64::MAX);
                p.geometries.iter().find(|g| g.id as u64 == id).map(|g| g.id).ok_or_else(|| miss(format!("#{id}")))
            }
            Json::String(s) => {
                let t = s.trim();
                if let Some(g) = p.geometries.iter().find(|g| g.name == t) {
                    return Ok(g.id);
                }
                let low = t.to_lowercase();
                let ci: Vec<&GeometryAsset> = p.geometries.iter().filter(|g| g.name.to_lowercase() == low).collect();
                if ci.len() == 1 {
                    return Ok(ci[0].id);
                }
                if let Ok(id) = t.trim_start_matches('#').parse::<u32>()
                    && let Some(g) = p.geometry(id)
                {
                    return Ok(g.id);
                }
                let n = norm(t);
                let hits: Vec<&GeometryAsset> = p.geometries.iter().filter(|g| norm(&g.name) == n).collect();
                if hits.len() == 1 {
                    return Ok(hits[0].id);
                }
                Err(miss(format!("'{t}'")))
            }
            _ => Err("a geometry asset is given by its id or name".into()),
        }
    }

    pub(super) fn find_geometry_arg(p: &Project, a: &Json, k: &str) -> Result<u32, String> {
        let v = arg(a, k)
            .or_else(|| if k == "asset" { arg(a, "asset_id") } else { None })
            .ok_or_else(|| format!("missing '{k}'"))?;
        find_geometry(p, v)
    }

    fn reject_unknown_keys(o: &Map<String, Json>, allowed: &[&str], op: &str) -> Result<(), String> {
        for k in o.keys() {
            if !allowed.contains(&k.as_str()) {
                return Err(format!("{op}: unknown field '{k}'; valid fields: {}", allowed.join(", ")));
            }
        }
        Ok(())
    }

    fn parse_param_num(v: &Json, unit: &str, field: &str) -> Result<ParamNum, String> {
        if let Some(inner) = params::param_ref(v) {
            if inner.contains(';') {
                return Err(format!("'{field}': expected a scalar expression, got '{inner}'"));
            }
            let text = if !inner.contains(|c: char| "+-*/^(),[]".contains(c)) && inner.contains(char::is_whitespace) {
                format!("[{inner}]")
            } else {
                inner
            };
            crate::expr::parse(&text).map_err(|e| format!("'{field}': expression '{text}': {}", e.msg))?;
            return Ok(ParamNum::Expr(text));
        }
        if let Some(x) = params::num_in(v, unit) {
            return Ok(ParamNum::Num(x));
        }
        if let Json::String(s) = v {
            let t = s.trim();
            if !t.is_empty() {
                crate::expr::parse(t).map_err(|e| format!("'{field}': invalid value '{t}' ({})", e.msg))?;
                return Ok(ParamNum::Expr(t.to_string()));
            }
        }
        Err(format!("'{field}' must be a number{} or a \"[param]\" expression", if unit.is_empty() { String::new() } else { format!(" [{unit}]") }))
    }

    fn parse_param_v2(v: &Json, unit: &str, field: &str) -> Result<ParamV2, String> {
        match v {
            Json::Array(a) if a.len() == 2 => Ok([parse_param_num(&a[0], unit, field)?, parse_param_num(&a[1], unit, field)?]),
            Json::Object(o) => {
                let x = o.get("x").or_else(|| o.get("u")).ok_or_else(|| format!("'{field}' object needs 'x' and 'y'"))?;
                let y = o.get("y").or_else(|| o.get("v")).ok_or_else(|| format!("'{field}' object needs 'x' and 'y'"))?;
                Ok([parse_param_num(x, unit, field)?, parse_param_num(y, unit, field)?])
            }
            Json::String(s) => {
                let inner = params::param_ref(v).unwrap_or_else(|| s.trim().to_string());
                if inner.contains(';') {
                    let parts: Vec<&str> = inner.split(';').map(str::trim).collect();
                    if parts.len() != 2 {
                        return Err(format!("'{field}' needs 2 components separated by ';'"));
                    }
                    return Ok([parse_param_num(&Json::String(parts[0].into()), unit, field)?, parse_param_num(&Json::String(parts[1].into()), unit, field)?]);
                }
                let nums: Vec<f64> = s.split(|c: char| c == ',' || c.is_whitespace()).filter(|x| !x.is_empty()).map(|x| x.parse::<f64>()).collect::<Result<_, _>>().map_err(|_| format!("'{field}' must be [x, y]"))?;
                if nums.len() == 2 && nums.iter().all(|x| x.is_finite()) {
                    Ok(v2_num([nums[0], nums[1]]))
                } else {
                    Err(format!("'{field}' must be [x, y]"))
                }
            }
            _ => Err(format!("'{field}' must be [x, y]")),
        }
    }

    fn parse_param_v3(v: &Json, unit: &str, field: &str) -> Result<ParamV3, String> {
        match v {
            Json::Array(a) if a.len() == 3 => Ok([parse_param_num(&a[0], unit, field)?, parse_param_num(&a[1], unit, field)?, parse_param_num(&a[2], unit, field)?]),
            Json::Object(o) => {
                let x = o.get("x").ok_or_else(|| format!("'{field}' object needs 'x', 'y', 'z'"))?;
                let y = o.get("y").ok_or_else(|| format!("'{field}' object needs 'x', 'y', 'z'"))?;
                let z = o.get("z").ok_or_else(|| format!("'{field}' object needs 'x', 'y', 'z'"))?;
                Ok([parse_param_num(x, unit, field)?, parse_param_num(y, unit, field)?, parse_param_num(z, unit, field)?])
            }
            Json::String(s) => {
                let inner = params::param_ref(v).unwrap_or_else(|| s.trim().to_string());
                if inner.contains(';') {
                    let parts: Vec<&str> = inner.split(';').map(str::trim).collect();
                    if parts.len() != 3 {
                        return Err(format!("'{field}' needs 3 expressions separated by ';'"));
                    }
                    return Ok([parse_param_num(&Json::String(parts[0].into()), unit, field)?, parse_param_num(&Json::String(parts[1].into()), unit, field)?, parse_param_num(&Json::String(parts[2].into()), unit, field)?]);
                }
                params::vec3_of(v).map(v3_num).ok_or_else(|| format!("'{field}' must be [x, y, z]"))
            }
            _ => Err(format!("'{field}' must be [x, y, z]")),
        }
    }

    fn req_field<'a>(o: &'a Map<String, Json>, keys: &[&str], op: &str) -> Result<&'a Json, String> {
        for k in keys {
            if let Some(v) = o.get(*k).filter(|v| !v.is_null()) {
                return Ok(v);
            }
        }
        Err(format!("{op}: missing required field '{}'", keys[0]))
    }

    fn opt_field<'a>(o: &'a Map<String, Json>, keys: &[&str]) -> Option<&'a Json> {
        keys.iter().find_map(|k| o.get(*k).filter(|v| !v.is_null()))
    }

    fn req_num(o: &Map<String, Json>, keys: &[&str], unit: &str, op: &str) -> Result<ParamNum, String> {
        parse_param_num(req_field(o, keys, op)?, unit, keys[0])
    }

    fn opt_num(o: &Map<String, Json>, keys: &[&str], unit: &str, default: f64) -> Result<ParamNum, String> {
        match opt_field(o, keys) {
            Some(v) => parse_param_num(v, unit, keys[0]),
            None => Ok(ParamNum::Num(default)),
        }
    }

    fn req_v2(o: &Map<String, Json>, keys: &[&str], unit: &str, op: &str) -> Result<ParamV2, String> {
        parse_param_v2(req_field(o, keys, op)?, unit, keys[0])
    }

    fn opt_v2(o: &Map<String, Json>, keys: &[&str], unit: &str, default: [f64; 2]) -> Result<ParamV2, String> {
        match opt_field(o, keys) {
            Some(v) => parse_param_v2(v, unit, keys[0]),
            None => Ok(v2_num(default)),
        }
    }

    fn req_v3(o: &Map<String, Json>, keys: &[&str], unit: &str, op: &str) -> Result<ParamV3, String> {
        parse_param_v3(req_field(o, keys, op)?, unit, keys[0])
    }

    fn opt_v3(o: &Map<String, Json>, keys: &[&str], unit: &str, default: [f64; 3]) -> Result<ParamV3, String> {
        match opt_field(o, keys) {
            Some(v) => parse_param_v3(v, unit, keys[0]),
            None => Ok(v3_num(default)),
        }
    }

    fn f64_v2(v: &Json, field: &str) -> Result<[f64; 2], String> {
        match v {
            Json::Array(a) if a.len() == 2 => {
                let x = params::num_in(&a[0], "m").ok_or_else(|| format!("'{field}[0]' must be a number"))?;
                let y = params::num_in(&a[1], "m").ok_or_else(|| format!("'{field}[1]' must be a number"))?;
                Ok([x, y])
            }
            _ => Err(format!("'{field}' must be [x, y]")),
        }
    }

    fn f64_v3(v: &Json, field: &str) -> Result<[f64; 3], String> {
        params::vec3_of(v).ok_or_else(|| format!("'{field}' must be [x, y, z]"))
    }

    fn parse_seg(v: &Json) -> Result<Seg, String> {
        let o = v.as_object().ok_or("each sketch segment must be an object")?;
        if let Some(ty) = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()) {
            return match norm(ty).as_str() {
                "line" => {
                    reject_unknown_keys(o, &["type", "kind", "to"], "Sketch.Line")?;
                    Ok(Seg::Line { to: f64_v2(req_field(o, &["to"], "Line")?, "to")? })
                }
                "arc" => {
                    reject_unknown_keys(o, &["type", "kind", "mid", "to"], "Sketch.Arc")?;
                    Ok(Seg::Arc {
                        mid: f64_v2(req_field(o, &["mid"], "Arc")?, "mid")?,
                        to: f64_v2(req_field(o, &["to"], "Arc")?, "to")?,
                    })
                }
                "quad" | "quadratic" | "quadraticbezier" => {
                    reject_unknown_keys(o, &["type", "kind", "c", "to"], "Sketch.Quad")?;
                    Ok(Seg::Quad {
                        c: f64_v2(req_field(o, &["c"], "Quad")?, "c")?,
                        to: f64_v2(req_field(o, &["to"], "Quad")?, "to")?,
                    })
                }
                "cubic" | "cubicbezier" => {
                    reject_unknown_keys(o, &["type", "kind", "c1", "c2", "to"], "Sketch.Cubic")?;
                    Ok(Seg::Cubic {
                        c1: f64_v2(req_field(o, &["c1"], "Cubic")?, "c1")?,
                        c2: f64_v2(req_field(o, &["c2"], "Cubic")?, "c2")?,
                        to: f64_v2(req_field(o, &["to"], "Cubic")?, "to")?,
                    })
                }
                "spline" => {
                    reject_unknown_keys(o, &["type", "kind", "through", "pts"], "Sketch.Spline")?;
                    let arr = req_field(o, &["through", "pts"], "Spline")?.as_array().ok_or("Spline 'through' must be an array of [x, y]")?;
                    let through = arr.iter().map(|p| f64_v2(p, "through")).collect::<Result<Vec<_>, _>>()?;
                    Ok(Seg::Spline { through })
                }
                _ => Err(format!("unknown sketch segment type '{ty}'; use Line, Arc, Quad, Cubic, or Spline")),
            };
        }
        serde_json::from_value::<Seg>(v.clone())
            .map_err(|_| "sketch segment needs 'type' (Line, Arc, Quad, Cubic, or Spline)".into())
    }

    /// Parses embedded base64 import data for `Effect::Edits` tools. Path-only filesystem imports are
    /// rejected here and redirected to `import_geometry` (`Effect::Files`).
    fn parse_import_source(o: &Map<String, Json>, op: &str) -> Result<ImportSource, String> {
        let src_obj = if let Some(src_val) = o.get("src") {
            reject_unknown_keys(o, &["type", "kind", "src"], op)?;
            let inner = src_val.as_object().ok_or_else(|| format!("{op}: 'src' must be an object"))?;
            reject_unknown_keys(inner, &["path", "embedded_b64", "sha256", "scale", "offset", "crease"], op)?;
            inner
        } else {
            reject_unknown_keys(o, &["type", "kind", "path", "embedded_b64", "sha256", "scale", "offset", "crease"], op)?;
            o
        };
        let path = src_obj.get("path").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let embedded_b64 = src_obj.get("embedded_b64").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        if embedded_b64.is_none() {
            if path.is_some() {
                return Err(format!("{op}: path-based file imports cannot run inside Effect::Edits tools; use import_geometry (or pass 'embedded_b64' bytes)"));
            }
            return Err(format!("{op}: missing 'embedded_b64' (or use import_geometry to import a file path from disk)"));
        }
        let sha256 = src_obj.get("sha256").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let scale = src_obj.get("scale").map(|v| params::num_of(v).ok_or("import 'scale' must be a number")).transpose()?.unwrap_or(1.0);
        let offset = src_obj.get("offset").map(|v| f64_v3(v, "offset")).transpose()?.unwrap_or([0.0; 3]);
        let crease = src_obj.get("crease").map(|v| params::num_in(v, "deg").ok_or("import 'crease' must be a number [deg]")).transpose()?.unwrap_or(DEFAULT_CREASE_ANGLE);
        let src = ImportSource { path: path.unwrap_or_default(), embedded_b64, sha256, scale, offset, crease };
        let _ = src.embedded_bytes_with_hash()?;
        Ok(src)
    }

    fn parse_bool_op(s: &str) -> Result<BoolOpOrMod, String> {
        match norm(s).as_str() {
            "union" | "add" | "or" => Ok(BoolOpOrMod::Union),
            "subtract" | "sub" | "diff" | "difference" | "cut" => Ok(BoolOpOrMod::Subtract),
            "intersect" | "and" | "common" => Ok(BoolOpOrMod::Intersect),
            "partition" | "split" => Ok(BoolOpOrMod::Partition),
            "modify" | "mod" => Ok(BoolOpOrMod::Modify),
            _ => Err(format!("unknown op '{s}'; use Union, Subtract, Intersect, Partition, or Modify")),
        }
    }

    fn parse_extrude_target(p: Option<&Project>, v: &Json, op_name: &str) -> Result<ExtrudeTarget, String> {
        if let Some(aid) = params::num_of(v).filter(|x| *x >= 0.0 && x.fract() == 0.0) {
            return Ok(ExtrudeTarget::Profile { asset_id: aid as u32, profile: None });
        }
        if let Some(name) = v.as_str()
            && let Some(proj) = p
        {
            let aid = find_geometry(proj, &Json::String(name.to_string()))?;
            return Ok(ExtrudeTarget::Profile { asset_id: aid, profile: None });
        }
        let o = v.as_object().ok_or_else(|| format!("{op_name} 'profile' must be {{asset_id, profile?}} or {{features: [...]}}"))?;
        let kind = o.get("kind").or_else(|| o.get("type")).and_then(|x| x.as_str()).map(norm);
        if kind.as_deref() == Some("profile") || o.contains_key("asset_id") || o.contains_key("asset") {
            reject_unknown_keys(o, &["kind", "type", "asset_id", "asset", "profile"], &format!("{op_name}.Profile"))?;
            let asset_val = o.get("asset").or_else(|| o.get("asset_id")).ok_or_else(|| format!("{op_name} Profile target needs 'asset_id' (or 'asset')"))?;
            let aid = if let Some(proj) = p {
                find_geometry(proj, asset_val)?
            } else {
                params::num_of(asset_val)
                    .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                    .map(|x| x as u32)
                    .ok_or_else(|| format!("{op_name} Profile target needs integer 'asset_id'"))?
            };
            let profile = o.get("profile").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            return Ok(ExtrudeTarget::Profile { asset_id: aid, profile });
        }
        reject_unknown_keys(o, &["kind", "type", "features"], &format!("{op_name}.Inline"))?;
        let arr = o.get("features").and_then(|x| x.as_array()).ok_or_else(|| format!("{op_name} Inline target needs 'features' array"))?;
        let mut features = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let fo = item.as_object().ok_or("each inline 2D feature must be an object")?;
            let shape_val = if fo.contains_key("shape") {
                reject_unknown_keys(fo, &["shape", "op", "name", "enabled", "id"], &format!("{op_name}.Inline.feature"))?;
                fo.get("shape").unwrap()
            } else {
                item
            };
            let (shape, def_op) = parse_geom_op(p, GeomDim::D2, shape_val)?;
            let op = match fo.get("op").and_then(|x| x.as_str()) {
                Some(s) => parse_bool_op(s)?,
                None => def_op,
            };
            let name = fo.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let enabled = fo.get("enabled").and_then(params::bool_of).unwrap_or(true);
            features.push(GeomFeature { id: (i + 1) as u32, name, enabled, op, region: None, shape });
        }
        Ok(ExtrudeTarget::Inline { features })
    }

    fn parse_geom_op(p: Option<&Project>, dim: GeomDim, v: &Json) -> Result<(GeomOp, BoolOpOrMod), String> {
        let o = v.as_object().ok_or("shape must be an object with 'type'")?;
        let ty = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()).ok_or("shape object needs 'type'")?;
        let n = norm(ty);
        let u32_vec = |key: &str| -> Result<Vec<u32>, String> {
            let arr = o.get(key).and_then(|x| x.as_array()).ok_or_else(|| format!("{ty}: '{key}' must be an array of integers"))?;
            arr.iter().map(|x| params::num_of(x).filter(|n| *n >= 0.0 && n.fract() == 0.0).map(|n| n as u32).ok_or_else(|| format!("{ty}: '{key}' entries must be non-negative integers"))).collect()
        };
        let (shape, def_op) = match n.as_str() {
            // ---- 1D
            "line" => {
                reject_unknown_keys(o, &["type", "kind", "a", "b"], "Line")?;
                (
                    GeomOp::Line { a: opt_v3(o, &["a"], "m", [0.0, 0.0, 0.0])?, b: opt_v3(o, &["b"], "m", [1.0, 0.0, 0.0])? },
                    BoolOpOrMod::Union,
                )
            }
            "arc" => {
                reject_unknown_keys(o, &["type", "kind", "center", "start", "axis", "angle_deg", "angle"], "Arc")?;
                (
                    GeomOp::Arc {
                        center: opt_v3(o, &["center"], "m", [0.0; 3])?,
                        start: req_v3(o, &["start"], "m", "Arc")?,
                        axis: opt_v3(o, &["axis"], "", [0.0, 0.0, 1.0])?,
                        angle_deg: req_num(o, &["angle_deg", "angle"], "deg", "Arc")?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "polyline" => {
                reject_unknown_keys(o, &["type", "kind", "pts", "points", "closed"], "Polyline")?;
                let arr = req_field(o, &["pts", "points"], "Polyline")?.as_array().ok_or("Polyline 'pts' must be an array")?;
                let closed = o.get("closed").and_then(params::bool_of).unwrap_or(false);
                let pts = arr
                    .iter()
                    .map(|p| {
                        if let Ok(v3) = parse_param_v3(p, "m", "pts") {
                            Ok(v3)
                        } else {
                            let v2 = parse_param_v2(p, "m", "pts")?;
                            Ok([v2[0].clone(), v2[1].clone(), ParamNum::Num(0.0)])
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                (GeomOp::Polyline { pts, closed }, BoolOpOrMod::Union)
            }
            "helix" => {
                reject_unknown_keys(o, &["type", "kind", "center", "axis", "radius", "r", "pitch", "turns"], "Helix")?;
                (
                    GeomOp::Helix {
                        center: opt_v3(o, &["center"], "m", [0.0; 3])?,
                        axis: opt_v3(o, &["axis"], "", [0.0, 0.0, 1.0])?,
                        radius: req_num(o, &["radius", "r"], "m", "Helix")?,
                        pitch: req_num(o, &["pitch"], "m", "Helix")?,
                        turns: opt_num(o, &["turns"], "", 5.0)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "spline" => {
                reject_unknown_keys(o, &["type", "kind", "ctrl", "pts", "points", "closed", "samples"], "Spline")?;
                let arr = req_field(o, &["ctrl", "pts", "points"], "Spline")?.as_array().ok_or("Spline 'ctrl' must be an array of [x, y, z]")?;
                let ctrl = arr.iter().map(|p| parse_param_v3(p, "m", "ctrl")).collect::<Result<Vec<_>, _>>()?;
                let closed = o.get("closed").and_then(params::bool_of).unwrap_or(false);
                let samples = o.get("samples").and_then(params::num_of).map(|x| x.max(8.0) as usize).unwrap_or(48);
                (GeomOp::Spline { ctrl, closed, samples }, BoolOpOrMod::Union)
            }
            "pointscsv" | "pointsfile" => (GeomOp::PointsCsv { src: parse_import_source(o, "PointsCsv")? }, BoolOpOrMod::Union),

            // ---- 2D
            "rect" | "rectangle" => {
                reject_unknown_keys(o, &["type", "kind", "center", "size", "angle_deg", "angle"], "Rect")?;
                (
                    GeomOp::Rect {
                        center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                        size: opt_v2(o, &["size"], "m", [1.0, 0.5])?,
                        angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "circle" => {
                reject_unknown_keys(o, &["type", "kind", "center", "radius", "r"], "Circle")?;
                (
                    GeomOp::Circle {
                        center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                        radius: opt_num(o, &["radius", "r"], "m", 0.1)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "ellipse" => {
                reject_unknown_keys(o, &["type", "kind", "center", "semi", "angle_deg", "angle"], "Ellipse")?;
                (
                    GeomOp::Ellipse {
                        center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                        semi: opt_v2(o, &["semi"], "m", [0.2, 0.1])?,
                        angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "polygon" => {
                reject_unknown_keys(o, &["type", "kind", "pts", "points"], "Polygon")?;
                let arr = req_field(o, &["pts", "points"], "Polygon")?.as_array().ok_or("Polygon 'pts' must be an array of [x, y]")?;
                let pts = arr.iter().map(|p| parse_param_v2(p, "m", "pts")).collect::<Result<Vec<_>, _>>()?;
                (GeomOp::Polygon { pts }, BoolOpOrMod::Union)
            }
            "regularpolygon" | "regpoly" => {
                reject_unknown_keys(o, &["type", "kind", "center", "radius", "r", "sides", "angle_deg", "angle"], "RegularPolygon")?;
                (
                    GeomOp::RegularPolygon {
                        center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                        radius: opt_num(o, &["radius", "r"], "m", 0.1)?,
                        sides: o.get("sides").and_then(params::num_of).map(|x| x.max(3.0) as usize).unwrap_or(6),
                        angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "airfoilnaca" | "airfoil" | "naca" => {
                reject_unknown_keys(o, &["type", "kind", "code", "chord", "origin", "angle_deg", "angle", "n_pts"], "AirfoilNaca")?;
                let code = o.get("code").and_then(|x| x.as_str()).unwrap_or("0012").trim().to_string();
                let n_pts = o.get("n_pts").and_then(params::num_of).map(|x| x.max(16.0) as usize).unwrap_or(80);
                (
                    GeomOp::AirfoilNaca {
                        code,
                        chord: opt_num(o, &["chord"], "m", 1.0)?,
                        origin: opt_v2(o, &["origin"], "m", [0.0, 0.0])?,
                        angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                        n_pts,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "sketch" => {
                reject_unknown_keys(o, &["type", "kind", "start", "segs", "segments", "closed"], "Sketch")?;
                let start = req_v2(o, &["start"], "m", "Sketch")?;
                let arr = req_field(o, &["segs", "segments"], "Sketch")?.as_array().ok_or("Sketch 'segs' must be an array")?;
                let segs = arr.iter().map(parse_seg).collect::<Result<Vec<_>, _>>()?;
                let closed = o.get("closed").and_then(params::bool_of).unwrap_or(true);
                (GeomOp::Sketch { start, segs, closed }, BoolOpOrMod::Union)
            }
            "shellmeshimport" | "shellmesh" => (GeomOp::ShellMeshImport { src: parse_import_source(o, "ShellMeshImport")? }, BoolOpOrMod::Union),

            // ---- 3D
            "box" => {
                reject_unknown_keys(o, &["type", "kind", "center", "size", "rot_deg", "rot"], "Box")?;
                (
                    GeomOp::Box {
                        center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                        size: opt_v3(o, &["size"], "m", [0.2, 0.1, 0.1])?,
                        rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "sphere" => {
                reject_unknown_keys(o, &["type", "kind", "center", "radius", "r"], "Sphere")?;
                (
                    GeomOp::Sphere {
                        center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                        radius: opt_num(o, &["radius", "r"], "m", 0.05)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "cylinder" => {
                reject_unknown_keys(o, &["type", "kind", "a", "b", "radius", "r"], "Cylinder")?;
                (
                    GeomOp::Cylinder {
                        a: opt_v3(o, &["a"], "m", [0.0, 0.0, -0.05])?,
                        b: opt_v3(o, &["b"], "m", [0.0, 0.0, 0.05])?,
                        radius: opt_num(o, &["radius", "r"], "m", 0.03)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "cone" => {
                reject_unknown_keys(o, &["type", "kind", "a", "b", "ra", "r1", "rb", "r2"], "Cone")?;
                (
                    GeomOp::Cone {
                        a: opt_v3(o, &["a"], "m", [0.0, 0.0, 0.0])?,
                        b: opt_v3(o, &["b"], "m", [0.0, 0.0, 0.1])?,
                        ra: opt_num(o, &["ra", "r1"], "m", 0.05)?,
                        rb: opt_num(o, &["rb", "r2"], "m", 0.02)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "torus" => {
                reject_unknown_keys(o, &["type", "kind", "center", "axis", "major", "minor"], "Torus")?;
                (
                    GeomOp::Torus {
                        center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                        axis: opt_v3(o, &["axis"], "", [0.0, 0.0, 1.0])?,
                        major: opt_num(o, &["major"], "m", 0.1)?,
                        minor: opt_num(o, &["minor"], "m", 0.02)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "ellipsoid" => {
                reject_unknown_keys(o, &["type", "kind", "center", "semi"], "Ellipsoid")?;
                (
                    GeomOp::Ellipsoid {
                        center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                        semi: opt_v3(o, &["semi"], "m", [0.1, 0.05, 0.03])?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "extrude2d" | "extrude" => {
                reject_unknown_keys(o, &["type", "kind", "profile", "origin", "rot_deg", "rot", "dir"], "Extrude2D")?;
                (
                    GeomOp::Extrude2D {
                        profile: Box::new(parse_extrude_target(p, req_field(o, &["profile"], "Extrude2D")?, "Extrude2D")?),
                        origin: opt_v3(o, &["origin"], "m", [0.0, 0.0, 0.0])?,
                        rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                        dir: req_v3(o, &["dir"], "m", "Extrude2D")?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "revolve2d" | "revolve" => {
                reject_unknown_keys(o, &["type", "kind", "profile", "origin", "rot_deg", "rot", "axis_origin", "axis_dir", "angle_deg", "angle"], "Revolve2D")?;
                (
                    GeomOp::Revolve2D {
                        profile: Box::new(parse_extrude_target(p, req_field(o, &["profile"], "Revolve2D")?, "Revolve2D")?),
                        origin: opt_v3(o, &["origin"], "m", [0.0, 0.0, 0.0])?,
                        rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                        axis_origin: opt_v3(o, &["axis_origin"], "m", [0.0, 0.0, 0.0])?,
                        axis_dir: opt_v3(o, &["axis_dir"], "", [0.0, 1.0, 0.0])?,
                        angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 360.0)?,
                    },
                    BoolOpOrMod::Union,
                )
            }
            "surfaceimport" | "surfacemesh" => (GeomOp::SurfaceImport { src: parse_import_source(o, "SurfaceImport")? }, BoolOpOrMod::Union),
            "volumeimport" | "volumemesh" => (GeomOp::VolumeImport { src: parse_import_source(o, "VolumeImport")? }, BoolOpOrMod::Union),
            "import" => {
                let src = parse_import_source(o, "Import")?;
                match dim {
                    GeomDim::D1 => (GeomOp::PointsCsv { src }, BoolOpOrMod::Union),
                    GeomDim::D2 => (GeomOp::ShellMeshImport { src }, BoolOpOrMod::Union),
                    GeomDim::D3 => {
                        let (_, k) = infer_import_kind(&src.path, Some(GeomDim::D3), None)?;
                        if k == "VolumeImport" {
                            (GeomOp::VolumeImport { src }, BoolOpOrMod::Union)
                        } else {
                            (GeomOp::SurfaceImport { src }, BoolOpOrMod::Union)
                        }
                    }
                }
            }

            // ---- Modifiers
            "transform" => {
                reject_unknown_keys(o, &["type", "kind", "translate", "rot_deg", "rot", "scale"], "Transform")?;
                (
                    GeomOp::Transform {
                        translate: opt_v3(o, &["translate"], "m", [0.0, 0.0, 0.0])?,
                        rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                        scale: opt_num(o, &["scale"], "", 1.0)?,
                    },
                    BoolOpOrMod::Modify,
                )
            }
            "fillet" => {
                reject_unknown_keys(o, &["type", "kind", "edge_ids", "radius", "r"], "Fillet")?;
                (
                    GeomOp::Fillet {
                        edge_ids: u32_vec("edge_ids")?,
                        radius: req_num(o, &["radius", "r"], "m", "Fillet")?,
                    },
                    BoolOpOrMod::Modify,
                )
            }
            "chamfer" => {
                reject_unknown_keys(o, &["type", "kind", "edge_ids", "dist", "d"], "Chamfer")?;
                (
                    GeomOp::Chamfer {
                        edge_ids: u32_vec("edge_ids")?,
                        dist: req_num(o, &["dist", "d"], "m", "Chamfer")?,
                    },
                    BoolOpOrMod::Modify,
                )
            }
            "compoundpartition" | "partition" => {
                reject_unknown_keys(o, &["type", "kind", "targets"], "CompoundPartition")?;
                (GeomOp::CompoundPartition { targets: u32_vec("targets")? }, BoolOpOrMod::Partition)
            }
            _ => {
                let valid = match dim {
                    GeomDim::D1 => "Line, Arc, Polyline, Helix, Spline, PointsCsv, Transform",
                    GeomDim::D2 => "Rect, Circle, Ellipse, Polygon, RegularPolygon, AirfoilNaca, Sketch, Polyline, ShellMeshImport, Transform",
                    GeomDim::D3 => "Box, Sphere, Cylinder, Cone, Torus, Ellipsoid, Extrude2D, Revolve2D, SurfaceImport, VolumeImport, PointsCsv, Transform, Fillet, Chamfer, CompoundPartition",
                };
                return Err(format!("unknown shape type '{ty}' for {} geometry; valid types: {valid}", dim_label(dim)));
            }
        };
        if !shape.allowed_in(dim) {
            return Err(format!("shape '{ty}' is not supported in a {} GeometryAsset", dim_label(dim)));
        }
        Ok((shape, def_op))
    }

    fn fmt_pnum(n: &ParamNum) -> String {
        match n {
            ParamNum::Num(v) => fmt_num(*v),
            ParamNum::Expr(s) => format!("\"{s}\""),
        }
    }

    fn fmt_pv2(v: &ParamV2) -> String {
        format!("[{}, {}]", fmt_pnum(&v[0]), fmt_pnum(&v[1]))
    }

    fn fmt_pv3(v: &ParamV3) -> String {
        format!("[{}, {}, {}]", fmt_pnum(&v[0]), fmt_pnum(&v[1]), fmt_pnum(&v[2]))
    }

    fn fmt_f3(v: [f64; 3]) -> String {
        format!("[{}, {}, {}]", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
    }

    fn fmt_import_src(src: &ImportSource) -> String {
        let mut s = format!("path={:?}, scale={}, offset={}, crease={}", src.path, fmt_num(src.scale), fmt_f3(src.offset), fmt_num(src.crease));
        if src.embedded_b64.is_some() {
            s += ", embedded=true";
        }
        s
    }

    fn fmt_extrude_target(t: &ExtrudeTarget) -> String {
        match t {
            ExtrudeTarget::Inline { features } => format!("Inline({} feature(s))", features.len()),
            ExtrudeTarget::Profile { asset_id, profile } => match profile {
                Some(pr) => format!("Profile(asset=#{asset_id}, profile='{pr}')"),
                None => format!("Profile(asset=#{asset_id})"),
            },
        }
    }

    fn fmt_geom_op(op: &GeomOp) -> String {
        match op {
            GeomOp::Line { a, b } => format!("Line {{a={}, b={}}}", fmt_pv3(a), fmt_pv3(b)),
            GeomOp::Arc { center, start, axis, angle_deg } => format!("Arc {{center={}, start={}, axis={}, angle_deg={}}}", fmt_pv3(center), fmt_pv3(start), fmt_pv3(axis), fmt_pnum(angle_deg)),
            GeomOp::Polyline { pts, closed } => format!("Polyline {{{} pts, closed={closed}}}", pts.len()),
            GeomOp::Helix { center, axis, radius, pitch, turns } => format!("Helix {{center={}, axis={}, radius={}, pitch={}, turns={}}}", fmt_pv3(center), fmt_pv3(axis), fmt_pnum(radius), fmt_pnum(pitch), fmt_pnum(turns)),
            GeomOp::Spline { ctrl, closed, samples } => format!("Spline {{{} ctrl, closed={closed}, samples={samples}}}", ctrl.len()),
            GeomOp::PointsCsv { src } => format!("PointsCsv {{{}}}", fmt_import_src(src)),
            GeomOp::Rect { center, size, angle_deg } => format!("Rect {{center={}, size={}, angle_deg={}}}", fmt_pv2(center), fmt_pv2(size), fmt_pnum(angle_deg)),
            GeomOp::Circle { center, radius } => format!("Circle {{center={}, radius={}}}", fmt_pv2(center), fmt_pnum(radius)),
            GeomOp::Ellipse { center, semi, angle_deg } => format!("Ellipse {{center={}, semi={}, angle_deg={}}}", fmt_pv2(center), fmt_pv2(semi), fmt_pnum(angle_deg)),
            GeomOp::Polygon { pts } => format!("Polygon {{{} pts}}", pts.len()),
            GeomOp::RegularPolygon { center, radius, sides, angle_deg } => format!("RegularPolygon {{center={}, radius={}, sides={sides}, angle_deg={}}}", fmt_pv2(center), fmt_pnum(radius), fmt_pnum(angle_deg)),
            GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => format!("AirfoilNaca {{code='{code}', chord={}, origin={}, angle_deg={}, n_pts={n_pts}}}", fmt_pnum(chord), fmt_pv2(origin), fmt_pnum(angle_deg)),
            GeomOp::Sketch { start, segs, closed } => format!("Sketch {{start={}, {} segs, closed={closed}}}", fmt_pv2(start), segs.len()),
            GeomOp::ShellMeshImport { src } => format!("ShellMeshImport {{{}}}", fmt_import_src(src)),
            GeomOp::Box { center, size, rot_deg } => format!("Box {{center={}, size={}, rot_deg={}}}", fmt_pv3(center), fmt_pv3(size), fmt_pv3(rot_deg)),
            GeomOp::Sphere { center, radius } => format!("Sphere {{center={}, radius={}}}", fmt_pv3(center), fmt_pnum(radius)),
            GeomOp::Cylinder { a, b, radius } => format!("Cylinder {{a={}, b={}, radius={}}}", fmt_pv3(a), fmt_pv3(b), fmt_pnum(radius)),
            GeomOp::Cone { a, b, ra, rb } => format!("Cone {{a={}, b={}, ra={}, rb={}}}", fmt_pv3(a), fmt_pv3(b), fmt_pnum(ra), fmt_pnum(rb)),
            GeomOp::Torus { center, axis, major, minor } => format!("Torus {{center={}, axis={}, major={}, minor={}}}", fmt_pv3(center), fmt_pv3(axis), fmt_pnum(major), fmt_pnum(minor)),
            GeomOp::Ellipsoid { center, semi } => format!("Ellipsoid {{center={}, semi={}}}", fmt_pv3(center), fmt_pv3(semi)),
            GeomOp::Extrude2D { profile, origin, rot_deg, dir } => format!("Extrude2D {{profile={}, origin={}, rot_deg={}, dir={}}}", fmt_extrude_target(profile), fmt_pv3(origin), fmt_pv3(rot_deg), fmt_pv3(dir)),
            GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => format!("Revolve2D {{profile={}, origin={}, rot_deg={}, axis_origin={}, axis_dir={}, angle_deg={}}}", fmt_extrude_target(profile), fmt_pv3(origin), fmt_pv3(rot_deg), fmt_pv3(axis_origin), fmt_pv3(axis_dir), fmt_pnum(angle_deg)),
            GeomOp::SurfaceImport { src } => format!("SurfaceImport {{{}}}", fmt_import_src(src)),
            GeomOp::VolumeImport { src } => format!("VolumeImport {{{}}}", fmt_import_src(src)),
            GeomOp::Transform { translate, rot_deg, scale } => format!("Transform {{translate={}, rot_deg={}, scale={}}}", fmt_pv3(translate), fmt_pv3(rot_deg), fmt_pnum(scale)),
            GeomOp::Fillet { edge_ids, radius } => format!("Fillet {{edge_ids={edge_ids:?}, radius={}}}", fmt_pnum(radius)),
            GeomOp::Chamfer { edge_ids, dist } => format!("Chamfer {{edge_ids={edge_ids:?}, dist={}}}", fmt_pnum(dist)),
            GeomOp::CompoundPartition { targets } => format!("CompoundPartition {{targets={targets:?}}}"),
            GeomOp::Unknown => "Unknown {}".into(),
        }
    }

    fn fmt_selector(sel: &GeomSelector) -> String {
        match sel {
            GeomSelector::CadFace { feature, face } => format!("CadFace {{feature={feature}, face={face}}}"),
            GeomSelector::CadEdge { feature, edge } => format!("CadEdge {{feature={feature}, edge={edge}}}"),
            GeomSelector::CadVertex { feature, vertex } => format!("CadVertex {{feature={feature}, vertex={vertex}}}"),
            GeomSelector::Tangent { seed, angle_deg } => format!("Tangent {{seed={}, angle_deg={}}}", fmt_f3(*seed), fmt_num(*angle_deg)),
            GeomSelector::TangentEdge { seed, angle_deg, crease } => format!("TangentEdge {{seed={}, angle_deg={}, crease={}}}", fmt_f3(*seed), fmt_num(*angle_deg), fmt_num(*crease)),
            GeomSelector::Plane { point, normal, tol } => format!("Plane {{point={}, normal={}, tol={}}}", fmt_f3(*point), fmt_f3(*normal), fmt_num(*tol)),
            GeomSelector::Box { min, max } => format!("Box {{min={}, max={}}}", fmt_f3(*min), fmt_f3(*max)),
            GeomSelector::Sphere { center, radius } => format!("Sphere {{center={}, radius={}}}", fmt_f3(*center), fmt_num(*radius)),
            GeomSelector::Paint { pts, radius } => format!("Paint {{{} pts, radius={}}}", pts.len(), fmt_num(*radius)),
            GeomSelector::Nearest { point } => format!("Nearest {{point={}}}", fmt_f3(*point)),
            GeomSelector::Region { name } => format!("Region {{name='{name}'}}"),
            GeomSelector::All => "All {}".into(),
        }
    }

    fn preview_bounds(prev: &PreviewMesh) -> Option<([f64; 3], [f64; 3])> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for p in prev.verts.iter().chain(&prev.edge_pts).chain(&prev.vertices) {
            any = true;
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        any.then_some((lo, hi))
    }

    fn preview_text(asset: &GeometryAsset, p: &Project) -> String {
        let env = case_env(&p.cases, 0);
        match eval_preview(asset, &env, Some(&p.geometries)) {
            Ok(prev) => {
                let mut parts = vec![];
                if let Some((lo, hi)) = preview_bounds(&prev) {
                    parts.push(format!("bounds=[{}..{}, {}..{}, {}..{}] m", fmt_num(lo[0]), fmt_num(hi[0]), fmt_num(lo[1]), fmt_num(hi[1]), fmt_num(lo[2]), fmt_num(hi[2])));
                }
                if prev.props.volume > 0.0 {
                    parts.push(format!("volume={} m³", fmt_num(prev.props.volume)));
                }
                if prev.props.area > 0.0 {
                    parts.push(format!("area={} m²", fmt_num(prev.props.area)));
                }
                if prev.props.volume > 0.0 || prev.props.area > 0.0 {
                    let c = prev.props.centroid;
                    parts.push(format!("centroid=({}, {}, {}) m", fmt_num(c[0]), fmt_num(c[1]), fmt_num(c[2])));
                }
                if !prev.open_profiles.is_empty() {
                    let names: Vec<&str> = prev.open_profiles.keys().map(String::as_str).collect();
                    parts.push(format!("profiles=[{}]", names.join(", ")));
                }
                if parts.is_empty() {
                    "preview: empty".into()
                } else {
                    format!("preview: {}", parts.join(", "))
                }
            }
            Err(e) => format!("preview warning: {e}"),
        }
    }

    fn parse_entity_kind(s: &str) -> Result<GeomEntityKind, String> {
        match norm(s).as_str() {
            "face" | "surface" | "patch" => Ok(GeomEntityKind::Face),
            "line" | "edge" | "curve" => Ok(GeomEntityKind::Line),
            "point" | "vertex" | "node" => Ok(GeomEntityKind::Point),
            "volume" | "region" | "solid" => Ok(GeomEntityKind::Volume),
            _ => Err(format!("unknown entity_kind '{s}'; use Face, Line, Point, or Volume")),
        }
    }

    fn parse_domain(s: &str) -> Result<Domain, String> {
        match norm(s).as_str() {
            "mech" | "3d" | "3dmechanical" | "mechanical" => Ok(Domain::Mech),
            "shaft" | "1dshaft" => Ok(Domain::Shaft),
            "vehicle" => Ok(Domain::Vehicle),
            "acoustic" | "acoustics" => Ok(Domain::Acoustic),
            "electric" | "electrical" | "electricalpin" => Ok(Domain::Electric),
            "signal" | "control" | "controlsignal" => Ok(Domain::Signal),
            "heat" | "thermal" => Ok(Domain::Heat),
            "gas" | "gasflow" => Ok(Domain::Gas),
            "fluid" | "cfd" | "cfdflow" => Ok(Domain::Fluid),
            "refrigerant" | "refrig" => Ok(Domain::Refrigerant),
            "valvetrain" => Ok(Domain::Valvetrain),
            "liquid" | "hydraulic" | "hyd" | "coolant" => Ok(Domain::Liquid),
            "duct" | "ductacoustic" | "ductacoustics" => Ok(Domain::Duct),
            _ => Err(format!("unknown domain '{s}'; use Mech, Heat, Fluid, Acoustic, Electric, Gas, Shaft, Vehicle, Signal, Refrigerant, Valvetrain, Liquid, or Duct")),
        }
    }

    fn parse_selector(v: &Json) -> Result<GeomSelector, String> {
        let o = v.as_object().ok_or("each selector must be an object with 'type'")?;
        let ty = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()).ok_or("selector needs 'type'")?;
        let u32_f = |k: &str, def: Option<u32>| -> Result<u32, String> {
            match o.get(k) {
                Some(val) => params::num_of(val).filter(|x| *x >= 0.0 && x.fract() == 0.0).map(|x| x as u32).ok_or_else(|| format!("{ty}: '{k}' must be a non-negative integer")),
                None => def.ok_or_else(|| format!("{ty}: missing '{k}'")),
            }
        };
        match norm(ty).as_str() {
            "plane" => {
                reject_unknown_keys(o, &["type", "kind", "point", "normal", "tol"], "Plane")?;
                Ok(GeomSelector::Plane {
                    point: f64_v3(req_field(o, &["point"], "Plane")?, "point")?,
                    normal: f64_v3(req_field(o, &["normal"], "Plane")?, "normal")?,
                    tol: o.get("tol").map(|x| params::num_in(x, "m").ok_or("Plane 'tol' must be a number [m]")).transpose()?.unwrap_or(1e-4),
                })
            }
            "box" => {
                reject_unknown_keys(o, &["type", "kind", "min", "max"], "Box")?;
                Ok(GeomSelector::Box {
                    min: f64_v3(req_field(o, &["min"], "Box")?, "min")?,
                    max: f64_v3(req_field(o, &["max"], "Box")?, "max")?,
                })
            }
            "sphere" => {
                reject_unknown_keys(o, &["type", "kind", "center", "radius", "r"], "Sphere")?;
                Ok(GeomSelector::Sphere {
                    center: f64_v3(req_field(o, &["center"], "Sphere")?, "center")?,
                    radius: params::num_in(req_field(o, &["radius", "r"], "Sphere")?, "m").ok_or("Sphere 'radius' must be a number [m]")?,
                })
            }
            "nearest" => {
                reject_unknown_keys(o, &["type", "kind", "point"], "Nearest")?;
                Ok(GeomSelector::Nearest {
                    point: f64_v3(req_field(o, &["point"], "Nearest")?, "point")?,
                })
            }
            "cadface" => {
                reject_unknown_keys(o, &["type", "kind", "feature", "face"], "CadFace")?;
                Ok(GeomSelector::CadFace {
                    feature: u32_f("feature", Some(0))?,
                    face: u32_f("face", None)?,
                })
            }
            "cadedge" => {
                reject_unknown_keys(o, &["type", "kind", "feature", "edge"], "CadEdge")?;
                Ok(GeomSelector::CadEdge {
                    feature: u32_f("feature", Some(0))?,
                    edge: u32_f("edge", None)?,
                })
            }
            "cadvertex" => {
                reject_unknown_keys(o, &["type", "kind", "feature", "vertex"], "CadVertex")?;
                Ok(GeomSelector::CadVertex {
                    feature: u32_f("feature", Some(0))?,
                    vertex: u32_f("vertex", None)?,
                })
            }
            "tangent" => {
                reject_unknown_keys(o, &["type", "kind", "seed", "angle_deg", "angle"], "Tangent")?;
                Ok(GeomSelector::Tangent {
                    seed: f64_v3(req_field(o, &["seed"], "Tangent")?, "seed")?,
                    angle_deg: o.get("angle_deg").or_else(|| o.get("angle")).map(|x| params::num_in(x, "deg").ok_or("Tangent 'angle_deg' must be a number [deg]")).transpose()?.unwrap_or(30.0),
                })
            }
            "tangentedge" => {
                reject_unknown_keys(o, &["type", "kind", "seed", "angle_deg", "angle", "crease"], "TangentEdge")?;
                Ok(GeomSelector::TangentEdge {
                    seed: f64_v3(req_field(o, &["seed"], "TangentEdge")?, "seed")?,
                    angle_deg: o.get("angle_deg").or_else(|| o.get("angle")).map(|x| params::num_in(x, "deg").ok_or("TangentEdge 'angle_deg' must be a number [deg]")).transpose()?.unwrap_or(30.0),
                    crease: o.get("crease").map(|x| params::num_in(x, "deg").ok_or("TangentEdge 'crease' must be a number [deg]")).transpose()?.unwrap_or(DEFAULT_CREASE_ANGLE),
                })
            }
            "region" => {
                reject_unknown_keys(o, &["type", "kind", "name"], "Region")?;
                Ok(GeomSelector::Region {
                    name: req_field(o, &["name"], "Region")?.as_str().ok_or("Region 'name' must be a string")?.to_string(),
                })
            }
            "all" => {
                reject_unknown_keys(o, &["type", "kind"], "All")?;
                Ok(GeomSelector::All)
            }
            _ => Err(format!("unknown selector type '{ty}'; use Plane, Box, Sphere, Nearest, CadFace, CadEdge, CadVertex, Tangent, TangentEdge, Region, or All")),
        }
    }

    fn parse_elem_shape(s: &str, dim: GeomDim) -> Result<ElemShape, String> {
        let shape = match norm(s).as_str() {
            "seg2" => ElemShape::Seg2,
            "seg3" => ElemShape::Seg3,
            "tri3" => ElemShape::Tri3,
            "tri6" => ElemShape::Tri6,
            "quad4" => ElemShape::Quad4,
            "quad8" => ElemShape::Quad8,
            "tet4" => ElemShape::Tet4,
            "tet10" => ElemShape::Tet10,
            "hex8" => ElemShape::Hex8,
            "hex20" => ElemShape::Hex20,
            _ => return Err(format!("unknown element shape '{s}'; use Seg2/Seg3 (1D), Tri3/Tri6/Quad4/Quad8 (2D), or Tet4/Tet10/Hex8/Hex20 (3D)")),
        };
        let want = match dim {
            GeomDim::D1 => 1,
            GeomDim::D2 => 2,
            GeomDim::D3 => 3,
        };
        if shape.dim() != want {
            let valid = match dim {
                GeomDim::D1 => "Seg2, Seg3",
                GeomDim::D2 => "Tri3, Tri6, Quad4, Quad8",
                GeomDim::D3 => "Tet4, Tet10, Hex8, Hex20",
            };
            return Err(format!("element shape '{s}' is {}D, incompatible with {} GeometryAsset (valid: {valid})", shape.dim(), dim_label(dim)));
        }
        Ok(shape)
    }

    fn asset_missing(p: &Project, id: u32) -> String {
        let ids: Vec<String> = p.geometries.iter().take(12).map(|g| format!("#{} '{}'", g.id, g.name)).collect();
        format!("no geometry asset #{id}; geometries: {}", if ids.is_empty() { "(none)".into() } else { ids.join(", ") })
    }

    fn bound_labels(p: &Project, asset_id: u32) -> Vec<String> {
        let mut bound: Vec<String> = p
            .components
            .iter()
            .filter_map(|c| {
                let gr = c.geom.as_ref().filter(|g| g.asset_id == asset_id)?;
                let mut t = format!("#{} {}", c.id, c.name);
                if let Some(r) = &gr.region {
                    t += &format!("(region={r})");
                }
                if let Some(pr) = &gr.profile {
                    t += &format!("[profile={pr}]");
                }
                Some(t)
            })
            .collect();
        for f in &p.nav {
            for c in &f.components {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                    bound.push(format!("{}:#{} {}", f.def, c.id, c.name));
                }
            }
        }
        let open: BTreeSet<&str> = p.nav.iter().map(|f| f.def.as_str()).collect();
        for sub in &p.subs {
            if open.contains(sub.name.as_str()) {
                continue;
            }
            for c in &sub.components {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                    bound.push(format!("{}:{}", sub.name, c.name));
                }
            }
        }
        bound
    }

    fn format_capped_bound(bound: &[String], empty_label: &str) -> String {
        if bound.is_empty() {
            return empty_label.to_string();
        }
        let shown: Vec<&str> = bound.iter().take(6).map(String::as_str).collect();
        let more = bound.len().saturating_sub(6);
        if more > 0 {
            format!("{}, … +{more}", shown.join(", "))
        } else {
            shown.join(", ")
        }
    }

    pub(super) fn list_geometries(p: &Project) -> String {
        if p.geometries.is_empty() {
            return "(no geometry assets in the model; use create_geometry, import_geometry, or add a geometry-bearing component)".into();
        }
        let mut s = format!("{} geometry asset(s):\n", p.geometries.len());
        for a in &p.geometries {
            let feats = if a.features.is_empty() {
                "0 features".into()
            } else if a.features.len() <= 6 {
                let list: Vec<String> = a.features.iter().map(|f| format!("#{} {}({})", f.id, f.op.name(), if f.name.is_empty() { "feat" } else { &f.name })).collect();
                format!("{} feature(s) [{}]", a.features.len(), list.join(", "))
            } else {
                format!("{} feature(s) (use get_geometry for all {} features)", a.features.len(), a.features.len())
            };
            let regs: Vec<String> = a.effective_regions().into_iter().map(|(i, n)| format!("{i}:{n}")).collect();
            let ifaces = if a.interfaces.is_empty() {
                "none".into()
            } else {
                a.interfaces.iter().map(|i| format!("{} ({:?}, {} sel)", i.name, i.entity_kind, i.selectors.len())).collect::<Vec<_>>().join(", ")
            };
            let mesh = match &a.mesh_spec {
                Some(ms) => format!("{}, {:?}, size={} m, min={} m, growth={}", if ms.enabled { "enabled" } else { "disabled" }, ms.shape, fmt_num(ms.size), fmt_num(ms.min_size), fmt_num(ms.growth)),
                None => "none".into(),
            };
            let bound = bound_labels(p, a.id);
            s += &format!(
                "  #{} '{}' ({}): {feats}\n    regions: {}\n    interfaces: {ifaces}\n    mesh: {mesh}\n    bound: {}\n",
                a.id,
                a.name,
                dim_label(a.dim),
                regs.join(", "),
                format_capped_bound(&bound, "(none)")
            );
        }
        s
    }

    pub(super) fn get_geometry(p: &Project, a: &Json) -> Result<String, String> {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let asset = p.geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?;
        let case_idx = u_arg(a, "case")?.unwrap_or(0);
        if case_idx >= p.cases.cases.len() {
            return Err(format!("no case {case_idx} (cases 0..{})", p.cases.cases.len().saturating_sub(1)));
        }
        let near = arg(a, "near").map(|v| f64_v3(v, "near")).transpose()?;
        let radius = f_arg(a, "radius")?;
        if let Some(r) = radius {
            if near.is_none() {
                return Err("'radius' requires 'near'".into());
            }
            if !r.is_finite() || r <= 0.0 {
                return Err("'radius' must be positive".into());
            }
        }
        let include_nodes = b_arg(a, "include_nodes")?.unwrap_or(false) || near.is_some();
        let max_nodes = u_arg(a, "max_nodes")?.unwrap_or(50).clamp(1, 200);

        let mut s = format!("#{} '{}' ({}, {} feature(s))\n", asset.id, asset.name, dim_label(asset.dim), asset.features.len());
        if asset.dim == GeomDim::D2 && (asset.plane.origin != [0.0; 3] || asset.plane.rot != [0.0; 3]) {
            s += &format!("plane: origin={} m, rot={} deg\n", fmt_f3(asset.plane.origin), fmt_f3(asset.plane.rot));
        }

        s += "features:\n";
        if asset.features.is_empty() {
            s += "  (none)\n";
        } else {
            for f in &asset.features {
                let nm = if f.name.is_empty() { "(unnamed)" } else { f.name.as_str() };
                let state = if f.enabled { "enabled" } else { "disabled" };
                let reg = f.region.as_deref().map(|r| format!(", region={r}")).unwrap_or_default();
                s += &format!("  #{} {} '{}' ({state}{reg}) {}\n", f.id, f.op.name(), nm, fmt_geom_op(&f.shape));
            }
        }

        let regs: Vec<String> = asset
            .effective_regions()
            .into_iter()
            .map(|(i, n)| {
                let note = asset.regions.iter().find(|r| r.name.trim() == n && !r.note.trim().is_empty()).map(|r| format!(" ({})", r.note.trim())).unwrap_or_default();
                format!("{i}:{n}{note}")
            })
            .collect();
        s += &format!("regions: {}\n", regs.join(", "));

        s += "interfaces:\n";
        if asset.interfaces.is_empty() {
            s += "  (none)\n";
        } else {
            for iface in &asset.interfaces {
                let mut extras = format!("surface_only={}", iface.surface_only);
                if let Some(ax) = iface.frame_axis {
                    extras += &format!(", frame_axis={}", fmt_f3(ax));
                }
                if let Some(dom) = iface.default_domain {
                    extras += &format!(", domain={dom:?}");
                }
                let sels: Vec<String> = iface.selectors.iter().map(fmt_selector).collect();
                s += &format!("  '{}' ({:?}, {extras}): [{}]\n", iface.name, iface.entity_kind, sels.join(", "));
                if let Some(ov) = asset.node_overrides.iter().find(|o| o.interface_name == iface.name) {
                    let cap_ids = |ids: &[u32]| -> String {
                        let shown: Vec<String> = ids.iter().take(20).map(u32::to_string).collect();
                        let more = ids.len().saturating_sub(20);
                        if more > 0 { format!("[{}, … +{more}]", shown.join(", ")) } else { format!("[{}]", shown.join(", ")) }
                    };
                    s += &format!(
                        "    node_overrides: +{} nodes {} / -{} nodes {} (+{} pts, -{} pts)\n",
                        ov.add_nodes.len(),
                        cap_ids(&ov.add_nodes),
                        ov.remove_nodes.len(),
                        cap_ids(&ov.remove_nodes),
                        ov.add_positions.len(),
                        ov.remove_positions.len()
                    );
                }
            }
        }

        let spec = asset.effective_mesh_spec();
        let preset_str = spec.preset.map(|pr| pr.label()).unwrap_or("Custom");
        let default_note = if asset.mesh_spec.is_none() { " (default)" } else { "" };
        s += &format!(
            "mesh_spec{default_note}: enabled={}, shape={:?}, preset={preset_str}, size={} m, min_size={} m, growth={}, auto_refine={}, crease_angle={}°\n",
            spec.enabled,
            spec.shape,
            fmt_num(spec.size),
            fmt_num(spec.min_size),
            fmt_num(spec.growth),
            spec.auto_refine,
            fmt_num(spec.crease_angle),
        );
        if !spec.ext.is_default() {
            s += &format!("mesh options (ext): {}\n", serde_json::to_string(&spec.ext).unwrap_or_default());
        }

        let bound = bound_labels(p, asset.id);
        s += &format!("bound: {}\n", format_capped_bound(&bound, "(none)"));
        let usage = p.geometry_usage(asset.id);
        if !usage.profile_assets.is_empty() {
            let profs: Vec<String> = usage.profile_assets.iter().take(6).map(|(id, nm)| format!("#{id} '{nm}'")).collect();
            let more = usage.profile_assets.len().saturating_sub(6);
            s += &format!("referenced as profile by: {}{}\n", profs.join(", "), if more > 0 { format!(", … +{more}") } else { String::new() });
        }

        if include_nodes {
            let env = case_env(&p.cases, case_idx);
            let mesh_opt = mesh_asset_ready_with_assets(asset, &env, Some(&p.geometries)).or_else(|| {
                if spec.enabled {
                    mesh_asset_with_assets(asset, &env, Some(&p.geometries), None).ok()
                } else {
                    None
                }
            });
            match mesh_opt {
                None => {
                    s += "nodes: meshing is disabled or unavailable on this asset (enable with mesh_geometry first)\n";
                }
                Some(mesh) => {
                    let mut rows: Vec<(usize, f64, bool)> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .filter_map(|(i, pos)| {
                            let is_b = mesh.boundary.get(i).copied().unwrap_or(false);
                            let d = if let Some(tgt) = near {
                                let dx = pos[0] - tgt[0];
                                let dy = pos[1] - tgt[1];
                                let dz = pos[2] - tgt[2];
                                (dx * dx + dy * dy + dz * dz).sqrt()
                            } else {
                                0.0
                            };
                            if let Some(rad) = radius
                                && d > rad
                            {
                                return None;
                            }
                            Some((i, d, is_b))
                        })
                        .collect();
                    if near.is_some() {
                        rows.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
                    }
                    let total_matching = rows.len();
                    let shown = total_matching.min(max_nodes);
                    s += &format!(
                        "nodes (showing {shown} of {total_matching} matching, total {} in mesh, topology_hash={:#x}):\n",
                        mesh.nodes.len(),
                        mesh_topology_hash(&mesh)
                    );
                    for (i, d, is_b) in rows.into_iter().take(max_nodes) {
                        let pos = mesh.nodes[i];
                        let suffix = match (near.is_some(), is_b) {
                            (true, true) => format!(" (d={} m, boundary)", fmt_num(d)),
                            (true, false) => format!(" (d={} m)", fmt_num(d)),
                            (false, true) => " (boundary)".into(),
                            (false, false) => String::new(),
                        };
                        s += &format!("  node #{i}: [{}, {}, {}] m{suffix}\n", fmt_num(pos[0]), fmt_num(pos[1]), fmt_num(pos[2]));
                    }
                }
            }
        }
        Ok(s)
    }

    pub(super) fn create_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
        if arg(a, "import_path").is_some() || arg(a, "import_kind").is_some() {
            return Err("create_geometry does not read files from disk; use import_geometry instead".into());
        }
        let preset = s_arg(a, "preset").map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("empty"));
        let explicit_dim = s_arg(a, "dim").map(parse_dim).transpose()?;

        let dim = match (&preset, explicit_dim) {
            (Some(pr), Some(d)) => {
                if let Some(pd) = infer_dim_from_preset(pr)
                    && pd != d
                {
                    return Err(format!("preset '{pr}' is {} but dim is {}", dim_label(pd), dim_label(d)));
                }
                d
            }
            (Some(pr), None) => infer_dim_from_preset(pr).ok_or_else(|| format!("unknown preset '{pr}'"))?,
            (None, Some(d)) => d,
            (None, None) => GeomDim::D3,
        };

        let plane_origin = match arg(a, "plane_origin") {
            Some(v) => f64_v3(v, "plane_origin")?,
            None => [0.0; 3],
        };
        let plane_rot = match arg(a, "plane_rot") {
            Some(v) => f64_v3(v, "plane_rot")?,
            None => [0.0; 3],
        };
        let name = s_arg(a, "name").map(str::trim).unwrap_or("").to_string();
        let mut asset = GeometryAsset {
            id: 0,
            name,
            dim,
            plane: Plane { origin: plane_origin, rot: plane_rot },
            ..Default::default()
        };
        if let Some(pr) = &preset {
            let mut obj = match arg(a, "params") {
                Some(v) => v.as_object().ok_or("'params' must be an object")?.clone(),
                None => Map::new(),
            };
            obj.insert("type".into(), Json::String(pr.clone()));
            let (shape, op) = parse_geom_op(Some(p), dim, &Json::Object(obj))?;
            let fid = asset.alloc_feature_id();
            asset.features.push(GeomFeature { id: fid, name: pr.clone(), enabled: true, op, region: None, shape });
        }

        let id = p.add_geometry(asset);
        let stored = p.geometry(id).ok_or("geometry not created")?;
        let extra = if stored.features.is_empty() {
            "empty".into()
        } else {
            preview_text(stored, p)
        };
        Ok(format!("created geometry asset_id={id} '{}' ({}, {} feature(s)); {extra}", stored.name, dim_label(stored.dim), stored.features.len()))
    }

    pub(super) fn import_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
        let path = s_arg(a, "path").or_else(|| s_arg(a, "import_path")).map(str::trim).filter(|s| !s.is_empty()).ok_or("missing required 'path'")?;
        let pth = std::path::Path::new(path);
        if !pth.is_file() {
            return Err(format!("import_geometry: file '{}' does not exist", pth.display()));
        }
        let import_kind = s_arg(a, "import_kind");
        let scale = f_arg(a, "scale")?.unwrap_or(1.0);
        let offset = match arg(a, "offset") {
            Some(v) => f64_v3(v, "offset")?,
            None => [0.0; 3],
        };
        let crease = f_arg(a, "crease")?.unwrap_or(DEFAULT_CREASE_ANGLE);
        let embed = b_arg(a, "embed")?.unwrap_or(false);
        let mut src = ImportSource { path: path.to_string(), scale, offset, crease, ..Default::default() };
        if embed {
            let bytes = std::fs::read(pth).map_err(|e| format!("{}: {e}", pth.display()))?;
            src.embed_bytes(&bytes);
        }

        let make_shape = |ty: &str, src: ImportSource| -> GeomOp {
            match ty {
                "VolumeImport" => GeomOp::VolumeImport { src },
                "ShellMeshImport" => GeomOp::ShellMeshImport { src },
                "PointsCsv" => GeomOp::PointsCsv { src },
                _ => GeomOp::SurfaceImport { src },
            }
        };

        if arg(a, "asset").is_some() || arg(a, "asset_id").is_some() {
            let asset_id = find_geometry_arg(p, a, "asset")?;
            let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
            let (_, ty) = infer_import_kind(path, Some(asset.dim), import_kind)?;
            let shape = make_shape(ty, src);
            if !shape.allowed_in(asset.dim) {
                return Err(format!("import kind '{ty}' is not supported in a {} GeometryAsset", dim_label(asset.dim)));
            }
            let op = match s_arg(a, "op") {
                Some(s) => parse_bool_op(s)?,
                None => BoolOpOrMod::Union,
            };
            let region = s_arg(a, "region").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            if let Some(ref rn) = region
                && !asset.regions.iter().any(|r| &r.name == rn)
            {
                asset.regions.push(RegionTag { name: rn.clone(), ..Default::default() });
            }
            let feat_name = s_arg(a, "name").map(str::trim).filter(|s| !s.is_empty()).unwrap_or(ty).to_string();
            let fid = asset.alloc_feature_id();
            asset.features.push(GeomFeature { id: fid, name: feat_name, enabled: true, op, region, shape });
            eval_preview(&asset, &case_env(&p.cases, 0), Some(&p.geometries))?;
            if let Some(slot) = p.geometry_mut(asset_id) {
                *slot = asset;
            }
            let deck = apply_deck_arg(p, a, path, asset_id)?;
            let stored = p.geometry(asset_id).ok_or("geometry missing")?;
            let prev = preview_text(stored, p);
            return Ok(format!(
                "imported '{}' as feature #{fid} ({ty}) into geometry #{asset_id} '{}' ({} feature(s){}){deck}; {prev}",
                path,
                stored.name,
                stored.features.len(),
                if embed { ", embedded" } else { "" }
            ));
        }

        let explicit_dim = s_arg(a, "dim").map(parse_dim).transpose()?;
        let (inferred, ty) = infer_import_kind(path, explicit_dim, import_kind)?;
        let dim = match explicit_dim {
            Some(d) if import_kind.is_none() && d != inferred => {
                return Err(format!("import '{path}' inferred as {}, incompatible with dim {}", dim_label(inferred), dim_label(d)));
            }
            Some(d) => d,
            None => inferred,
        };
        let shape = make_shape(ty, src);
        if !shape.allowed_in(dim) {
            return Err(format!("import kind '{ty}' is not supported in a {} GeometryAsset", dim_label(dim)));
        }
        let plane_origin = match arg(a, "plane_origin") {
            Some(v) => f64_v3(v, "plane_origin")?,
            None => [0.0; 3],
        };
        let plane_rot = match arg(a, "plane_rot") {
            Some(v) => f64_v3(v, "plane_rot")?,
            None => [0.0; 3],
        };
        let name = s_arg(a, "name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                pth.file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Imported Geometry")
                    .to_string()
            });
        let mut asset = GeometryAsset {
            id: 0,
            name,
            dim,
            plane: Plane { origin: plane_origin, rot: plane_rot },
            ..Default::default()
        };
        let fid = asset.alloc_feature_id();
        asset.features.push(GeomFeature { id: fid, name: ty.into(), enabled: true, op: BoolOpOrMod::Union, region: None, shape });
        eval_preview(&asset, &case_env(&p.cases, 0), Some(&p.geometries))?;
        let id = p.add_geometry(asset);
        let deck = apply_deck_arg(p, a, path, id)?;
        let stored = p.geometry(id).ok_or("geometry not created")?;
        let prev = preview_text(stored, p);
        Ok(format!(
            "imported '{}' -> geometry asset_id={id} '{}' ({}, {ty}{}){deck}; {prev}",
            path,
            stored.name,
            dim_label(stored.dim),
            if embed { ", embedded" } else { "" }
        ))
    }

    /// `import_geometry` with `apply_deck`: the supports, loads and material of a Nastran / Abaqus deck on the FE part `part`
    fn apply_deck_arg(p: &mut Project, a: &Json, path: &str, asset_id: u32) -> Result<String, String> {
        if !b_arg(a, "apply_deck")?.unwrap_or(false) {
            return Ok(String::new());
        }
        let name = super::resolve_comp_name(p, arg(a, "part").ok_or("apply_deck needs 'part'")?)?;
        let part = p.components.iter().find(|c| c.name == name).map(|c| c.id).ok_or_else(|| format!("no component '{name}'"))?;
        if p.comp(part).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id) != Some(asset_id) {
            p.bind_geometry(part, asset_id, None, None);
        }
        let r = crate::fe::deck::apply_deck(p, part, &crate::fe::deck::read(path)?)?;
        Ok(format!(
            "; deck applied to '{name}': {} support(s), {} load(s){}{}",
            r.supports,
            r.loads,
            if r.material { ", material" } else { "" },
            r.warnings.first().map(|w| format!(" (note: {w})")).unwrap_or_default()
        ))
    }

    pub(super) fn delete_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let report = p.remove_geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?;
        Ok(format!(
            "deleted geometry #{asset_id} '{}': unbound {} component(s), updated {} profile-referencing asset(s), pruned {} dangling connection(s)",
            report.name, report.unbound_components, report.affected_assets, report.pruned_connections
        ))
    }

    pub(super) fn rename_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let new_name = s_arg(a, "name").unwrap_or("").trim().to_string();
        if new_name.is_empty() {
            return Err("'name' must not be empty".into());
        }
        let old_name = p.geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?.name.clone();
        if old_name == new_name {
            return Ok(format!("geometry #{asset_id} is already named '{new_name}'"));
        }
        if p.geometries.iter().any(|g| g.id != asset_id && g.name == new_name) {
            let suggestion = p.unique_geometry_name(&new_name);
            return Err(format!("a geometry asset named '{new_name}' already exists (try '{suggestion}')"));
        }
        if let Some(slot) = p.geometry_mut(asset_id) {
            slot.name = new_name.clone();
        }
        Ok(format!("renamed geometry #{asset_id} '{old_name}' -> '{new_name}'"))
    }

    pub(super) fn duplicate_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
        let src_id = find_geometry_arg(p, a, "asset")?;
        let mut clone = p.geometry(src_id).cloned().ok_or_else(|| asset_missing(p, src_id))?;
        let src_name = clone.name.clone();
        let base_name = s_arg(a, "name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{src_name} Copy"));
        clone.name = p.unique_geometry_name(&base_name);
        let new_id = p.add_geometry(clone);
        let stored = p.geometry(new_id).ok_or("geometry not created")?;
        Ok(format!(
            "duplicated geometry #{src_id} '{src_name}' -> asset_id={new_id} '{}' ({}, {} feature(s))",
            stored.name,
            dim_label(stored.dim),
            stored.features.len()
        ))
    }

    pub(super) fn add_geometry_feature(p: &mut Project, a: &Json) -> Result<String, String> {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
        let action = s_arg(a, "action").unwrap_or("append");
        let msg = match norm(action).as_str() {
            "remove" | "delete" => {
                let fid = u_arg(a, "feature_id")?.ok_or("'feature_id' is required for action='remove'")? as u32;
                let before = asset.features.len();
                asset.features.retain(|f| f.id != fid);
                if asset.features.len() == before {
                    let ids: Vec<String> = asset.features.iter().map(|f| format!("#{}", f.id)).collect();
                    return Err(format!("geometry #{asset_id} has no feature #{fid}; features: {}", if ids.is_empty() { "(none)".into() } else { ids.join(", ") }));
                }
                format!("removed feature #{fid} from geometry #{asset_id} '{}'", asset.name)
            }
            "update" => {
                let fid = u_arg(a, "feature_id")?.ok_or("'feature_id' is required for action='update'")? as u32;
                let dim = asset.dim;
                let idx = asset.features.iter().position(|f| f.id == fid).ok_or_else(|| format!("geometry #{asset_id} has no feature #{fid}"))?;
                let mut f = asset.features[idx].clone();
                if let Some(sv) = arg(a, "shape") {
                    let (shape, _) = parse_geom_op(Some(p), dim, sv)?;
                    f.shape = shape;
                } else if !f.shape.allowed_in(dim) {
                    return Err(format!("feature #{fid} shape is not supported in a {} GeometryAsset", dim_label(dim)));
                }
                if let Some(op_s) = s_arg(a, "op") {
                    f.op = parse_bool_op(op_s)?;
                }
                if let Some(nm) = s_arg(a, "name") {
                    f.name = nm.to_string();
                }
                if let Some(en) = b_arg(a, "enabled")? {
                    f.enabled = en;
                }
                if let Some(rg) = s_arg(a, "region") {
                    let t = rg.trim();
                    f.region = (!t.is_empty()).then(|| t.to_string());
                    if let Some(ref rn) = f.region
                        && !asset.regions.iter().any(|r| &r.name == rn)
                    {
                        asset.regions.push(RegionTag { name: rn.clone(), ..Default::default() });
                    }
                }
                asset.features[idx] = f;
                format!("updated feature #{fid} on geometry #{asset_id} '{}'", asset.name)
            }
            "append" | "add" => {
                let sv = arg(a, "shape").ok_or("'shape' is required for action='append'")?;
                let (shape, def_op) = parse_geom_op(Some(p), asset.dim, sv)?;
                let op = match s_arg(a, "op") {
                    Some(s) => parse_bool_op(s)?,
                    None => def_op,
                };
                let fid = match u_arg(a, "feature_id")? {
                    Some(id) if id > 0 && !asset.features.iter().any(|f| f.id == id as u32) => {
                        let id = id as u32;
                        asset.next_feature_id = asset.next_feature_id.max(id.saturating_add(1));
                        id
                    }
                    Some(id) => return Err(format!("feature_id #{id} is invalid or already in use")),
                    None => asset.alloc_feature_id(),
                };
                let name = s_arg(a, "name").unwrap_or("").to_string();
                let enabled = b_arg(a, "enabled")?.unwrap_or(true);
                let region = s_arg(a, "region").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
                if let Some(ref rn) = region
                    && !asset.regions.iter().any(|r| &r.name == rn)
                {
                    asset.regions.push(RegionTag { name: rn.clone(), ..Default::default() });
                }
                let op_name = op.name();
                asset.features.push(GeomFeature { id: fid, name, enabled, op, region, shape });
                format!("added feature #{fid} ({op_name}) to geometry #{asset_id} '{}'", asset.name)
            }
            other => return Err(format!("unknown action '{other}'; use append, update, or remove")),
        };

        if let Some(slot) = p.geometry_mut(asset_id) {
            *slot = asset;
        }
        let preview = p.geometry(asset_id).map(|g| preview_text(g, p)).unwrap_or_default();
        Ok(format!("{msg} ({} feature(s)); {preview}", p.geometry(asset_id).map(|g| g.features.len()).unwrap_or(0)))
    }

    fn nearest_boundary_node(mesh: &Mesh, pt: [f64; 3]) -> Option<u32> {
        let mut candidates: Vec<u32> = mesh
            .boundary
            .iter()
            .enumerate()
            .filter_map(|(i, &is_b)| is_b.then_some(i as u32))
            .collect();
        if candidates.is_empty() {
            let mut seen = BTreeSet::new();
            for f in mesh.region_boundary_facets() {
                for &ni in &f.nodes {
                    if seen.insert(ni) {
                        candidates.push(ni);
                    }
                }
            }
        }
        if candidates.is_empty() {
            candidates.extend(0..mesh.nodes.len() as u32);
        }
        candidates
            .into_iter()
            .filter_map(|ni| {
                let p = mesh.nodes.get(ni as usize)?;
                let dx = p[0] - pt[0];
                let dy = p[1] - pt[1];
                let dz = p[2] - pt[2];
                Some((dx * dx + dy * dy + dz * dz, ni))
            })
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)))
            .map(|(_, ni)| ni)
    }

    pub(super) fn define_geometry_interface(p: &mut Project, a: &Json) -> Result<String, String> {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let name = s_arg(a, "name").unwrap_or("").trim().to_string();
        if name.is_empty() {
            return Err("'name' must not be empty".into());
        }
        let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
        if b_arg(a, "remove")?.unwrap_or(false) {
            let before = asset.interfaces.len();
            asset.interfaces.retain(|i| i.name != name);
            if asset.interfaces.len() == before {
                return Err(format!("geometry #{asset_id} has no interface '{name}'"));
            }
            asset.node_overrides.retain(|o| o.interface_name != name);
            if let Some(slot) = p.geometry_mut(asset_id) {
                *slot = asset;
            }
            let pruned = prune_dangling_geom_connections(p);
            let pruned_note = if pruned > 0 { format!("; removed {pruned} dangling connection(s)") } else { String::new() };
            return Ok(format!("removed interface '{name}' from geometry #{asset_id} and synchronized model connections{pruned_note}"));
        }

        let existing = asset.interfaces.iter().position(|i| i.name == name);
        let default_ek = match asset.dim {
            GeomDim::D1 => GeomEntityKind::Point,
            GeomDim::D2 => GeomEntityKind::Line,
            GeomDim::D3 => GeomEntityKind::Face,
        };
        let entity_kind = match s_arg(a, "entity_kind") {
            Some(s) => parse_entity_kind(s)?,
            None => existing.map(|i| asset.interfaces[i].entity_kind).unwrap_or(default_ek),
        };
        let mut selectors = match arg(a, "selectors") {
            Some(v) => {
                let arr = v.as_array().ok_or("'selectors' must be an array of selector objects")?;
                arr.iter().map(parse_selector).collect::<Result<Vec<_>, _>>()?
            }
            None => Vec::new(),
        };
        if let Some(sel_v) = arg(a, "selector") {
            selectors.push(parse_selector(sel_v)?);
        }
        if selectors.is_empty() {
            if let Some(idx) = existing {
                selectors = asset.interfaces[idx].selectors.clone();
            } else if arg(a, "add_nodes").is_none() && arg(a, "add_points").is_none() {
                return Err("give 'selectors' (or 'selector') for a new interface".into());
            }
        }
        let surface_only = match b_arg(a, "surface_only")? {
            Some(b) => b,
            None => existing.map(|i| asset.interfaces[i].surface_only).unwrap_or(entity_kind != GeomEntityKind::Volume),
        };
        let frame_axis = match arg(a, "frame_axis") {
            Some(v) => Some(f64_v3(v, "frame_axis")?),
            None => existing.and_then(|i| asset.interfaces[i].frame_axis),
        };
        let default_domain = match s_arg(a, "domain") {
            Some(s) => Some(parse_domain(s)?),
            None => existing.and_then(|i| asset.interfaces[i].default_domain),
        };
        let iface = GeomInterfaceDef { name: name.clone(), entity_kind, selectors, surface_only, frame_axis, default_domain };
        let sel_count = iface.selectors.len();
        if let Some(idx) = existing {
            asset.interfaces[idx] = iface;
        } else {
            asset.interfaces.push(iface);
        }

        let parse_ids = |key: &str| -> Result<Option<Vec<u32>>, String> {
            match arg(a, key) {
                None => Ok(None),
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| format!("'{key}' must be an array of node integers"))?;
                    let ids = arr.iter().map(|x| params::num_of(x).filter(|n| *n >= 0.0 && n.fract() == 0.0).map(|n| n as u32).ok_or_else(|| format!("'{key}' entries must be non-negative integers"))).collect::<Result<Vec<_>, _>>()?;
                    Ok(Some(ids))
                }
            }
        };
        let parse_pts = |key: &str| -> Result<Option<Vec<[f64; 3]>>, String> {
            match arg(a, key) {
                None => Ok(None),
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| format!("'{key}' must be an array of [x, y, z] m points"))?;
                    let pts = arr.iter().map(|p| f64_v3(p, key)).collect::<Result<Vec<_>, _>>()?;
                    Ok(Some(pts))
                }
            }
        };
        let add_ids = parse_ids("add_nodes")?;
        let rem_ids = parse_ids("remove_nodes")?;
        let add_pts = parse_pts("add_points")?;
        let rem_pts = parse_pts("remove_points")?;
        let mut ov_note = String::new();
        if add_ids.is_some() || rem_ids.is_some() || add_pts.is_some() || rem_pts.is_some() {
            let prev_ov = asset.node_overrides.iter().find(|o| o.interface_name == name).cloned();
            let mut add_nodes = add_ids.unwrap_or_else(|| prev_ov.as_ref().map(|o| o.add_nodes.clone()).unwrap_or_default());
            let mut remove_nodes = rem_ids.unwrap_or_else(|| prev_ov.as_ref().map(|o| o.remove_nodes.clone()).unwrap_or_default());
            let env = case_env(&p.cases, 0);
            let mesh_opt = mesh_asset_ready_with_assets(&asset, &env, Some(&p.geometries)).or_else(|| {
                if asset.effective_mesh_spec().enabled {
                    mesh_asset_with_assets(&asset, &env, Some(&p.geometries), None).ok()
                } else {
                    None
                }
            });
            if add_pts.as_ref().is_some_and(|v| !v.is_empty()) || rem_pts.as_ref().is_some_and(|v| !v.is_empty()) {
                let mesh = mesh_opt.as_ref().ok_or_else(|| {
                    format!("cannot snap 'add_points'/'remove_points': geometry #{asset_id} '{}' has no mesh (enable meshing or call mesh_geometry first)", asset.name)
                })?;
                if let Some(pts) = add_pts {
                    for pt in pts {
                        let nid = nearest_boundary_node(mesh, pt).ok_or("mesh has no nodes to snap 'add_points'")?;
                        if !add_nodes.contains(&nid) {
                            add_nodes.push(nid);
                        }
                    }
                }
                if let Some(pts) = rem_pts {
                    for pt in pts {
                        let nid = nearest_boundary_node(mesh, pt).ok_or("mesh has no nodes to snap 'remove_points'")?;
                        if !remove_nodes.contains(&nid) {
                            remove_nodes.push(nid);
                        }
                    }
                }
            }
            if let Some(ref mesh) = mesh_opt {
                for &nid in add_nodes.iter().chain(&remove_nodes) {
                    if (nid as usize) >= mesh.nodes.len() {
                        return Err(format!(
                            "node #{nid} is out of range (mesh has {} nodes; inspect valid IDs with get_geometry include_nodes=true)",
                            mesh.nodes.len()
                        ));
                    }
                }
            }
            let ov = match mesh_opt {
                Some(ref mesh) => record_node_override(mesh, &name, add_nodes, remove_nodes),
                None => NodeOverride { interface_name: name.clone(), add_nodes, remove_nodes, ..Default::default() },
            };
            ov_note = format!(", override (+{} / -{} nodes)", ov.add_nodes.len(), ov.remove_nodes.len());
            asset.node_overrides.retain(|o| o.interface_name != name);
            if !ov.add_nodes.is_empty() || !ov.remove_nodes.is_empty() {
                asset.node_overrides.push(ov);
            }
        }

        if let Some(slot) = p.geometry_mut(asset_id) {
            *slot = asset;
        }
        let pruned = prune_dangling_geom_connections(p);
        let pruned_note = if pruned > 0 { format!("; removed {pruned} dangling connection(s)") } else { String::new() };

        let env = case_env(&p.cases, 0);
        let resolved_note = if let Some(stored) = p.geometry(asset_id)
            && let Some(mesh) = mesh_asset_ready_with_assets(stored, &env, Some(&p.geometries))
            && let Ok(res) = resolve_interfaces(&mesh, stored, None)
            && let Some(r) = res.into_iter().find(|r| r.name == name)
        {
            format!("; resolved on cached mesh: {} node(s), {} facet(s)", r.nodes.len(), r.facets.len())
        } else {
            String::new()
        };
        Ok(format!(
            "{} interface '{name}' ({entity_kind:?}, {sel_count} selector(s){ov_note}) on geometry #{asset_id} and synchronized components{pruned_note}{resolved_note}",
            if existing.is_some() { "updated" } else { "added" }
        ))
    }

    fn comp_choice(comp: &Component, key: &str) -> String {
        if let Some(v) = comp.params.get(key) {
            match v {
                Value::Choice(s) | Value::Text(s) => return s.clone(),
                _ => {}
            }
        }
        if let Some(def) = library::def(&comp.kind)
            && let Some(pd) = def.param(key)
        {
            match &pd.default {
                Value::Choice(s) | Value::Text(s) => return s.clone(),
                _ => {}
            }
        }
        String::new()
    }

    fn bound_fe_shapes(p: &Project, asset_id: u32) -> Vec<(u32, String, String, ElemShape)> {
        let mut out = Vec::new();
        let mut scan = |comps: &[Component]| {
            for c in comps {
                if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id)
                    && matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid")
                {
                    let label = comp_choice(c, "element");
                    if let Some(info) = elem_info(&label) {
                        let mut sh = info.shape;
                        if c.kind == "fe_solid" {
                            let physics = comp_choice(c, "physics");
                            let mp = matches!(
                                physics.as_str(),
                                "Thermal (multiphysics)"
                                    | "Thermo-elastic (multiphysics)"
                                    | "Hyperelastic Neo-Hookean (multiphysics)"
                                    | "Hyperelastic Mooney-Rivlin (multiphysics)"
                                    | "Hyperelastic Ogden (multiphysics)"
                                    | "Elastoplastic J2 (multiphysics)"
                            );
                            if physics.starts_with("Scalar field") {
                                sh = ElemShape::Tet4;
                            } else if mp {
                                sh = sh.linear();
                            }
                        }
                        out.push((c.id, c.name.clone(), label, sh));
                    }
                }
            }
        };
        scan(&p.components);
        for f in &p.nav {
            scan(&f.components);
        }
        let open: BTreeSet<&str> = p.nav.iter().map(|f| f.def.as_str()).collect();
        for sub in &p.subs {
            if !open.contains(sub.name.as_str()) {
                scan(&sub.components);
            }
        }
        out
    }

    enum MeshPrep {
        Disabled(String),
        Ready {
            asset_id: u32,
            asset_name: String,
            stored: GeometryAsset,
            spec: MeshSpec,
            env: BTreeMap<String, (f64, String)>,
            all_assets: Vec<GeometryAsset>,
            shape_note: String,
        },
    }

    fn prepare_mesh_geometry(p: &mut Project, a: &Json) -> Result<MeshPrep, String> {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let case_idx = u_arg(a, "case")?.unwrap_or(0);
        if case_idx >= p.cases.cases.len() {
            return Err(format!("no case {case_idx} (cases 0..{})", p.cases.cases.len().saturating_sub(1)));
        }
        let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
        let fe_shapes = bound_fe_shapes(p, asset_id);
        let explicit_shape = s_arg(a, "shape").map(|s| parse_elem_shape(s, asset.dim)).transpose()?;

        let mut spec = asset.effective_mesh_spec();
        let mut shape_note = String::new();
        if let Some(sh) = explicit_shape {
            if let Some((cid, cname, label, comp_sh)) = fe_shapes.iter().find(|(_, _, _, cs)| *cs != sh) {
                return Err(format!(
                    "requested shape {:?} disagrees with bound FE component #{} '{}' element '{}' ({:?}); omit 'shape' to use the component's element shape or update the component's 'element' attribute with set_params",
                    sh, cid, cname, label, comp_sh
                ));
            }
            spec.shape = sh;
        } else if let Some((_, _, _, first_sh)) = fe_shapes.first() {
            spec.shape = *first_sh;
            if fe_shapes.iter().any(|(_, _, _, s)| s != first_sh) {
                let desc: Vec<String> = fe_shapes.iter().map(|(id, nm, _, s)| format!("#{id} '{nm}'={s:?}")).collect();
                shape_note = format!("; warning: bound FE components use differing element shapes ({}), using {:?}", desc.join(", "), first_sh);
            }
        }

        if let Some(en) = b_arg(a, "enabled")? {
            spec.enabled = en;
        }
        let explicit_preset = s_arg(a, "preset");
        if let Some(pr) = explicit_preset {
            if norm(pr) == "custom" {
                spec.preset = None;
            } else if let Some(level) = MeshPreset::from_str_opt(pr) {
                spec.preset = Some(level);
            } else {
                return Err(format!("unknown preset '{pr}'; use very_coarse, coarse, medium, fine, very_fine, or custom"));
            }
        }
        let mut custom_sizing = false;
        if let Some(sz) = f_arg(a, "size")? {
            if !sz.is_finite() || sz <= 0.0 {
                return Err("'size' must be positive".into());
            }
            spec.size = sz;
            custom_sizing = true;
        }
        if let Some(msz) = f_arg(a, "min_size")? {
            if !msz.is_finite() || msz <= 0.0 {
                return Err("'min_size' must be positive".into());
            }
            spec.min_size = msz;
            custom_sizing = true;
        }
        if let Some(gr) = f_arg(a, "growth")? {
            if gr < 1.0 {
                return Err("'growth' must be at least 1.0".into());
            }
            spec.growth = gr;
            custom_sizing = true;
        }
        if custom_sizing {
            if explicit_preset.is_some_and(|p| norm(p) != "custom") {
                return Err("cannot combine 'preset' with explicit 'size'/'min_size'/'growth'; omit 'preset' or set preset=\"custom\"".into());
            }
            spec.preset = None;
        }
        if let Some(ar) = b_arg(a, "auto_refine")? {
            spec.auto_refine = ar;
        }
        if let Some(ca) = f_arg(a, "crease_angle")? {
            spec.crease_angle = ca.clamp(0.0, 180.0);
        }
        if let Some(v) = a.get("ext") {
            spec.ext = serde_json::from_value(v.clone()).map_err(|e| format!("invalid 'ext' mesh options: {e}"))?;
        }
        let env = case_env(&p.cases, case_idx);
        if spec.preset.is_some()
            && let Ok(outcome) = eval_asset_cached(&asset, &env, Some(&p.geometries))
        {
            let eff = resolve_mesh_params(asset.dim, &outcome, &spec);
            spec.size = eff.size;
            spec.min_size = eff.min_size;
            spec.growth = eff.growth;
        }
        asset.mesh_spec = Some(spec.clone());
        let asset_name = asset.name.clone();
        if let Some(slot) = p.geometry_mut(asset_id) {
            *slot = asset;
        }
        if !spec.enabled {
            return Ok(MeshPrep::Disabled(format!("geometry #{asset_id}: meshing disabled ({:?}, size={} m){shape_note}", spec.shape, fmt_num(spec.size))));
        }
        let stored = p.geometry(asset_id).ok_or("geometry missing")?.clone();
        let all_assets = p.geometries.clone();
        Ok(MeshPrep::Ready { asset_id, asset_name, stored, spec, env, all_assets, shape_note })
    }

    fn format_mesh_output(
        stored: &GeometryAsset,
        spec: &MeshSpec,
        mesh: &Mesh,
        qual: &MeshQuality,
        resolved: Vec<ResolvedInterface>,
        shape_note: &str,
    ) -> String {
        let dih_str = if stored.dim == GeomDim::D3 {
            format!(", min_dihedral={}°", fmt_num(qual.min_dihedral_deg))
        } else {
            String::new()
        };
        let preset_str = match spec.preset {
            Some(pr) => format!(", preset={}", pr.label()),
            None => String::new(),
        };
        let mut s = format!(
            "meshed geometry #{} '{}' ({:?}{preset_str}, size={} m, min_size={} m, growth={}): {} nodes, {} elements; quality: min_jacobian={}, mean_jacobian={}{}{shape_note}",
            stored.id,
            stored.name,
            mesh.shape,
            fmt_num(spec.size),
            fmt_num(spec.min_size),
            fmt_num(spec.growth),
            qual.n_nodes,
            qual.n_elems,
            fmt_num(qual.min_jacobian),
            fmt_num(qual.mean_jacobian),
            dih_str,
        );
        if !qual.warnings.is_empty() {
            s += &format!("\n  quality warnings: {}", qual.warnings.join("; "));
        }
        for l in crate::fe::quality::mesh_report(mesh).log_lines() {
            s += "\n  ";
            s += &l;
        }
        for w in mesh.warnings.iter().filter(|w| w.starts_with("sizing:") || w.starts_with("inflation:") || w.starts_with("periodic") || w.starts_with("virtual topology") || w.starts_with("mesh options:")) {
            s += &format!("\n  {w}");
        }
        if !resolved.is_empty() {
            s += "\n  resolved interfaces:";
            for r in resolved {
                s += &format!("\n    {}: {} node(s), {} facet(s)", r.name, r.nodes.len(), r.facets.len());
                if !r.unmapped_overrides.is_empty() {
                    s += &format!(" [unmapped overrides: {}]", r.unmapped_overrides.join("; "));
                }
            }
        }
        s
    }

    pub(super) fn mesh_geometry(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
        let timeout = f_arg(a, "timeout_s")?.unwrap_or(60.0);
        if !timeout.is_finite() || timeout <= 0.0 {
            return Err("'timeout_s' must be positive".into());
        }
        let prep_slot = Arc::new(Mutex::new(None));
        let prep_out = prep_slot.clone();
        let a_clone = a.clone();
        acc.edit("mesh_geometry", Box::new(move |c| {
            let prep = prepare_mesh_geometry(c.project, &a_clone)?;
            c.touched = true;
            *prep_out.lock().unwrap_or_else(|e| e.into_inner()) = Some(prep);
            Ok(Json::Null)
        }))?;
        let prep = prep_slot.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("mesh_geometry: missing prep state")?;
        let MeshPrep::Ready { asset_id, asset_name, stored, spec, env, all_assets, shape_note } = prep else {
            return match prep {
                MeshPrep::Disabled(msg) => Ok(msg),
                MeshPrep::Ready { .. } => unreachable!(),
            };
        };

        let (tx, rx) = std::sync::mpsc::channel();
        let job_cancel = Arc::new(AtomicBool::new(cancel.load(Ordering::Relaxed)));
        let jc = job_cancel.clone();
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || {
                let res = (|| -> Result<String, String> {
                    let mesh = mesh_asset_with_assets(&stored, &env, Some(&all_assets), Some(&jc))?;
                    let qual = compute_mesh_quality(&mesh);
                    let preview = eval_preview(&stored, &env, Some(&all_assets)).ok();
                    let resolved = resolve_interfaces(&mesh, &stored, preview.as_ref())?;
                    Ok(format_mesh_output(&stored, &spec, &mesh, &qual, resolved, &shape_note))
                })();
                let _ = tx.send(res);
            })
            .map_err(|e| e.to_string())?;
        let t0 = std::time::Instant::now();
        let mut timed_out = false;
        loop {
            match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(res) => {
                    if timed_out && res.as_ref().is_err_and(|e| e == crate::fe::CANCELLED) {
                        return Err(format!("meshing geometry #{asset_id} '{asset_name}' timed out after {} s", fmt_num(timeout)));
                    }
                    return res;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if cancel.load(Ordering::Relaxed) {
                        job_cancel.store(true, Ordering::Relaxed);
                    } else if !timed_out && t0.elapsed().as_secs_f64() > timeout {
                        timed_out = true;
                        job_cancel.store(true, Ordering::Relaxed);
                    }
                    if timed_out && t0.elapsed().as_secs_f64() > timeout + 0.5 {
                        return Err(format!("meshing geometry #{asset_id} '{asset_name}' timed out after {} s", fmt_num(timeout)));
                    }
                }
                Err(_) => return Err(format!("meshing geometry #{asset_id} '{asset_name}' worker terminated unexpectedly")),
            }
        }
    }

    pub(super) fn bind_component_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
        let comp_id = find_arg(p, a, "component")?;
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let comp = p.comp(comp_id).cloned().ok_or("no such component")?;
        let asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;

        let Some(allowed_dims) = allowed_geom_dims(&comp) else {
            return Err(format!(
                "component #{} '{}' [{}] does not support geometry asset binding",
                comp.id, comp.name, comp.kind
            ));
        };
        if !allowed_dims.contains(&asset.dim) {
            let allowed_str: Vec<&str> = allowed_dims.iter().map(|d| dim_label(*d)).collect();
            return Err(format!(
                "geometry #{} '{}' is {}, incompatible with component #{} '{}' [{}] (allowed: {})",
                asset.id,
                asset.name,
                dim_label(asset.dim),
                comp.id,
                comp.name,
                comp.kind,
                allowed_str.join(" or ")
            ));
        }

        let region = s_arg(a, "region").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(ref reg) = region {
            let regs = asset.effective_regions();
            if !regs.iter().any(|(_, rn)| rn == reg) {
                let valid: Vec<&str> = regs.iter().map(|(_, n)| n.as_str()).collect();
                return Err(format!(
                    "geometry #{} '{}' has no region '{reg}'; valid regions: {}",
                    asset.id,
                    asset.name,
                    valid.join(", ")
                ));
            }
        }

        let profile = s_arg(a, "profile").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(ref prof) = profile {
            let has_feat_or_iface = asset.features.iter().any(|f| {
                f.enabled
                    && f.name == *prof
                    && matches!(
                        &f.shape,
                        GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. }
                    )
            }) || asset.interfaces.iter().any(|i| i.name == *prof);
            let preview_profiles = eval_preview(&asset, &case_env(&p.cases, 0), Some(&p.geometries))
                .map(|pm| pm.open_profiles)
                .unwrap_or_default();
            if !has_feat_or_iface && !preview_profiles.contains_key(prof) {
                let mut valid: BTreeSet<String> = preview_profiles.keys().cloned().collect();
                for f in &asset.features {
                    if f.enabled
                        && !f.name.trim().is_empty()
                        && matches!(
                            &f.shape,
                            GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. }
                        )
                    {
                        valid.insert(f.name.clone());
                    }
                }
                for i in &asset.interfaces {
                    valid.insert(i.name.clone());
                }
                let valid_str = if valid.is_empty() { "(none)".into() } else { valid.into_iter().collect::<Vec<_>>().join(", ") };
                return Err(format!(
                    "geometry #{} '{}' has no open profile '{prof}'; valid profiles: {valid_str}",
                    asset.id, asset.name
                ));
            }
        }

        p.bind_geometry(comp_id, asset_id, region.clone(), profile.clone());
        let pruned = prune_dangling_geom_connections(p);
        let pruned_note = if pruned > 0 { format!("; removed {pruned} dangling connection(s)") } else { String::new() };
        let asset_info = format!("'{}' ({})", asset.name, dim_label(asset.dim));
        let scope = match (&region, &profile) {
            (Some(r), Some(pr)) => format!(" (region='{r}', profile='{pr}')"),
            (Some(r), None) => format!(" (region='{r}')"),
            (None, Some(pr)) => format!(" (profile='{pr}')"),
            (None, None) => String::new(),
        };
        Ok(format!(
            "bound #{} '{}' to geometry #{asset_id} {asset_info}{scope}; interfaces: {}{pruned_note}",
            comp_id,
            name_of(p, comp_id),
            interfaces_str(&p.interfaces(comp_id))
        ))
    }
}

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

// =================================================================================================
// Parametric CAD, 2D Sketcher, Assemblies, Mate Migration & Simulation Prep
// =================================================================================================
mod cad_tools {
    use super::*;
    use omp_cad::{
        AssemblyAsset, AssemblyJoint, BoolOp, BooleanTarget, CadEntityId, CadFeatureKind, CadParam,
        CadPart, DimValue, EntityId, EvaluatedSolid, ExposedCadParam, FeatureOp, FluidVolumeMode,
        JointKind, JointMotorKind, JointMotorSpec, PartInstance, PhysicsRole, PointAnchor,
        PointRef, Sketch2D, SketchConstraint, SketchPlane, Transform3D, compute_mass_props,
        defeature_solid, evaluate_part, extract_beam_centerline, extract_closed_loops,
        extract_fluid_volume, extract_midsurface, heal_mesh, import_3mf, import_dxf_sketch,
        import_mjcf_str, import_obj, import_stl, import_urdf, is_mjcf_xml, measure_interference, migrate_joints, mjcf_to_assembly, solve_sketch,
    };
    use std::collections::{BTreeMap, HashMap};
    use std::path::Path;

    fn unique_comp_name(p: &Project, base: &str) -> String {
        let stem = base.trim();
        let stem = if stem.is_empty() { "Part" } else { stem };
        if !p.components.iter().any(|c| c.name == stem) {
            return stem.to_string();
        }
        let mut n = 2usize;
        loop {
            let cand = format!("{stem}_{n}");
            if !p.components.iter().any(|c| c.name == cand) {
                return cand;
            }
            n += 1;
        }
    }

    fn unique_asm_name(p: &Project, base: &str) -> String {
        let stem = base.trim();
        let stem = if stem.is_empty() { "Assembly" } else { stem };
        if !p.assemblies.iter().any(|a| a.name == stem) {
            return stem.to_string();
        }
        let mut n = 2usize;
        loop {
            let cand = format!("{stem}_{n}");
            if !p.assemblies.iter().any(|a| a.name == cand) {
                return cand;
            }
            n += 1;
        }
    }

    fn find_assembly_idx(p: &Project, name: Option<&str>) -> Result<usize, String> {
        if let Some(q) = name.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(i) = p.assemblies.iter().position(|a| a.name == q) {
                return Ok(i);
            }
            if let Some(i) = p.assemblies.iter().position(|a| a.name.eq_ignore_ascii_case(q)) {
                return Ok(i);
            }
            if let Ok(idx) = q.parse::<usize>()
                && idx < p.assemblies.len()
            {
                return Ok(idx);
            }
            let avail: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
            return Err(format!(
                "no assembly '{q}' (available: {})",
                if avail.is_empty() { "(none)".into() } else { avail.join(", ") }
            ));
        }
        match p.assemblies.len() {
            0 => Err("project has no CAD assemblies; create one with cad_create_sketch, cad_add_feature, or cad_import_assembly".into()),
            1 => Ok(0),
            _ => {
                let avail: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
                Err(format!("multiple assemblies exist ({}); specify 'assembly'", avail.join(", ")))
            }
        }
    }

    fn find_or_create_assembly_idx(p: &mut Project, name: Option<&str>) -> Result<usize, String> {
        if let Some(q) = name.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(i) = p.assemblies.iter().position(|a| a.name == q || a.name.eq_ignore_ascii_case(q)) {
                return Ok(i);
            }
            p.assemblies.push(AssemblyAsset::new(q));
            return Ok(p.assemblies.len() - 1);
        }
        if p.assemblies.is_empty() {
            p.assemblies.push(AssemblyAsset::new("Assembly"));
            Ok(0)
        } else if p.assemblies.len() == 1 {
            Ok(0)
        } else {
            let avail: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
            Err(format!("multiple assemblies exist ({}); specify 'assembly'", avail.join(", ")))
        }
    }

    fn find_part_idx(asm: &AssemblyAsset, part_q: Option<&str>) -> Result<usize, String> {
        if let Some(q) = part_q.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(i) = asm.parts.iter().position(|pt| pt.id == q || pt.name == q) {
                return Ok(i);
            }
            if let Some(i) = asm
                .parts
                .iter()
                .position(|pt| pt.id.eq_ignore_ascii_case(q) || pt.name.eq_ignore_ascii_case(q))
            {
                return Ok(i);
            }
            let avail: Vec<String> = asm.parts.iter().map(|pt| format!("{} ({})", pt.id, pt.name)).collect();
            return Err(format!(
                "assembly '{}' has no part '{q}' (parts: {})",
                asm.name,
                if avail.is_empty() { "(none)".into() } else { avail.join(", ") }
            ));
        }
        match asm.parts.len() {
            0 => Err(format!("assembly '{}' has no parts", asm.name)),
            1 => Ok(0),
            _ => {
                let avail: Vec<&str> = asm.parts.iter().map(|pt| pt.id.as_str()).collect();
                Err(format!("assembly '{}' has multiple parts ({}); specify 'part'", asm.name, avail.join(", ")))
            }
        }
    }

    fn find_or_create_part_idx(asm: &mut AssemblyAsset, part_q: Option<&str>) -> Result<usize, String> {
        if let Some(q) = part_q.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(i) = asm.parts.iter().position(|pt| {
                pt.id == q || pt.name == q || pt.id.eq_ignore_ascii_case(q) || pt.name.eq_ignore_ascii_case(q)
            }) {
                return Ok(i);
            }
            asm.parts.push(CadPart::new(q, q));
            if !asm.instances.iter().any(|inst| inst.part_id == q) {
                asm.instances.push(PartInstance {
                    id: q.to_string(),
                    name: q.to_string(),
                    part_id: q.to_string(),
                    transform: Transform3D::identity(),
                    fixed: false,
                    material_override: None,
                    physics_role: PhysicsRole::RigidBody,
                });
            }
            return Ok(asm.parts.len() - 1);
        }
        if asm.parts.is_empty() {
            let pid = "part_1".to_string();
            asm.parts.push(CadPart::new(&pid, &pid));
            asm.instances.push(PartInstance {
                id: pid.clone(),
                name: pid.clone(),
                part_id: pid,
                transform: Transform3D::identity(),
                fixed: false,
                material_override: None,
                physics_role: PhysicsRole::RigidBody,
            });
            Ok(0)
        } else if asm.parts.len() == 1 {
            Ok(0)
        } else {
            let avail: Vec<&str> = asm.parts.iter().map(|pt| pt.id.as_str()).collect();
            Err(format!("assembly '{}' has multiple parts ({}); specify 'part'", asm.name, avail.join(", ")))
        }
    }

    fn parse_vec3_opt(obj: &Map<String, Json>, key: &str, default: [f64; 3]) -> Result<[f64; 3], String> {
        match obj.get(key).filter(|v| !v.is_null()) {
            None => Ok(default),
            Some(v) => params::vec3_of(v).ok_or_else(|| format!("'{key}' must be [x, y, z]")),
        }
    }

    fn parse_dim_value(v: &Json, known_params: &BTreeMap<String, f64>) -> Result<DimValue, String> {
        if let Some(n) = num_of(v) {
            return Ok(DimValue::Value(n));
        }
        if let Some(s) = v.as_str() {
            let t = s.trim();
            if t.is_empty() {
                return Err("dimension value string is empty".into());
            }
            if known_params.contains_key(t) {
                return Ok(DimValue::Param(t.to_string()));
            }
            if let Some(n) = params::num_in(v, "m") {
                return Ok(DimValue::Value(n));
            }
            return Ok(DimValue::from(t));
        }
        Err(format!("invalid dimension value: {v}"))
    }

    fn parse_dim_opt(
        obj: &Map<String, Json>,
        key: &str,
        default: f64,
        known_params: &BTreeMap<String, f64>,
    ) -> Result<DimValue, String> {
        match obj.get(key).filter(|v| !v.is_null()) {
            None => Ok(DimValue::Value(default)),
            Some(v) => parse_dim_value(v, known_params),
        }
    }

    fn parse_point_ref(v: &Json) -> Result<PointRef, String> {
        let o = v.as_object().ok_or("PointRef must be an object {entity, anchor}")?;
        let eid = o
            .get("entity")
            .and_then(num_of)
            .filter(|x| *x >= 0.0 && x.fract() == 0.0)
            .map(|x| EntityId(x as u32))
            .ok_or("PointRef missing integer 'entity'")?;
        if let Some(c) = o.get("corner").and_then(num_of) {
            return Ok(PointRef::corner(eid, (c as u8) % 4));
        }
        if let Some(ci) = o.get("control").and_then(num_of) {
            return Ok(PointRef { entity: eid, anchor: PointAnchor::Control(ci.max(0.0) as usize) });
        }
        let anchor_str = o.get("anchor").and_then(|x| x.as_str()).unwrap_or("origin");
        let n = norm(anchor_str);
        let anchor = match n.as_str() {
            "origin" | "point" => PointAnchor::Origin,
            "start" | "p1" => PointAnchor::Start,
            "end" | "p2" => PointAnchor::End,
            "center" | "centre" => PointAnchor::Center,
            "midpoint" | "mid" => PointAnchor::Midpoint,
            "corner0" => PointAnchor::Corner(0),
            "corner1" => PointAnchor::Corner(1),
            "corner2" => PointAnchor::Corner(2),
            "corner3" => PointAnchor::Corner(3),
            s if s.starts_with("corner") => {
                let idx = s[6..].parse::<u8>().map_err(|_| format!("invalid corner anchor '{anchor_str}'"))?;
                PointAnchor::Corner(idx % 4)
            }
            s if s.starts_with("control") => {
                let idx = s[7..].parse::<usize>().map_err(|_| format!("invalid control anchor '{anchor_str}'"))?;
                PointAnchor::Control(idx)
            }
            _ => {
                return Err(format!(
                    "unknown PointAnchor '{anchor_str}'; use origin, start, end, center, midpoint, corner0..corner3, or control_N"
                ));
            }
        };
        Ok(PointRef { entity: eid, anchor })
    }

    fn parse_cad_entity_id(v: &Json, default_kind: omp_cad::CadEntityKind) -> Result<CadEntityId, String> {
        if let Some(s) = v.as_str() {
            let (fid_s, tag) = s
                .split_once(':')
                .ok_or_else(|| format!("entity id string '{s}' must be 'feature_id:tag'"))?;
            let fid = fid_s
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid feature_id in '{s}'"))?;
            return Ok(CadEntityId { feature_id: fid, kind: default_kind, tag: tag.trim().to_string() });
        }
        let o = v.as_object().ok_or("CadEntityId must be 'feature_id:tag' or {feature_id, tag}")?;
        let fid = o
            .get("feature_id")
            .and_then(num_of)
            .map(|x| x as u32)
            .ok_or("CadEntityId missing 'feature_id'")?;
        let tag = o
            .get("tag")
            .and_then(|x| x.as_str())
            .ok_or("CadEntityId missing 'tag'")?
            .to_string();
        Ok(CadEntityId { feature_id: fid, kind: default_kind, tag })
    }

    fn parse_entity_id_list(
        obj: &Map<String, Json>,
        key: &str,
        kind: omp_cad::CadEntityKind,
    ) -> Result<Vec<CadEntityId>, String> {
        let Some(arr) = obj.get(key).and_then(|v| v.as_array()) else {
            return Ok(Vec::new());
        };
        arr.iter().map(|v| parse_cad_entity_id(v, kind)).collect()
    }

    pub(super) fn cad_create_sketch(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_or_create_assembly_idx(p, s_arg(a, "assembly"))?;
        let part_idx = find_or_create_part_idx(&mut p.assemblies[asm_idx], s_arg(a, "part"))?;
        let asm_name = p.assemblies[asm_idx].name.clone();
        let part = &mut p.assemblies[asm_idx].parts[part_idx];
        let part_id = part.id.clone();

        let next_sk_id = part.sketches.iter().map(|s| s.id).max().unwrap_or(0) + 1;
        let sk_name = s_arg(a, "name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Sketch_{next_sk_id}"));

        let offset = f_arg(a, "offset")?.unwrap_or(0.0);
        let plane = match norm(s_arg(a, "plane").unwrap_or("xy")).as_str() {
            "xy" => SketchPlane::XY { z: offset },
            "xz" => SketchPlane::XZ { y: offset },
            "yz" => SketchPlane::YZ { x: offset },
            "custom" => {
                let origin = arg(a, "origin").and_then(params::vec3_of).unwrap_or([0.0; 3]);
                let x_axis = arg(a, "x_axis").and_then(params::vec3_of).unwrap_or([1.0, 0.0, 0.0]);
                let y_axis = arg(a, "y_axis").and_then(params::vec3_of).unwrap_or([0.0, 1.0, 0.0]);
                SketchPlane::Custom { origin, x_axis, y_axis }
            }
            other => return Err(format!("unknown plane '{other}'; use XY, XZ, YZ, or Custom")),
        };

        let mut sk = if let Some(dxf_text) = s_arg(a, "dxf") {
            let mut imported = import_dxf_sketch(dxf_text)?;
            imported.id = next_sk_id;
            imported.name = sk_name.clone();
            imported.plane = plane;
            imported
        } else if let Some(dxf_path) = s_arg(a, "dxf_path") {
            let text = std::fs::read_to_string(dxf_path)
                .map_err(|e| format!("cannot read DXF '{}': {e}", dxf_path))?;
            let mut imported = import_dxf_sketch(&text)?;
            imported.id = next_sk_id;
            imported.name = sk_name.clone();
            imported.plane = plane;
            imported
        } else {
            Sketch2D::new(next_sk_id, sk_name.clone(), plane)
        };

        if let Some(pmap) = arg(a, "params").and_then(|v| v.as_object()) {
            for (k, v) in pmap {
                let val = num_of(v).ok_or_else(|| format!("sketch param '{k}' must be a finite number"))?;
                sk.set_param(k.clone(), val);
            }
        }

        if let Some(ents) = arg(a, "entities").and_then(|v| v.as_array()) {
            for (ei, ev) in ents.iter().enumerate() {
                let o = ev
                    .as_object()
                    .ok_or_else(|| format!("entities[{ei}] must be an object with 'type'"))?;
                let ty = o
                    .get("type")
                    .or_else(|| o.get("kind"))
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| format!("entities[{ei}] missing 'type'"))?;
                let cons = o.get("construction").and_then(params::bool_of).unwrap_or(false);
                let num_k = |k: &str, def: f64| -> Result<f64, String> {
                    match o.get(k) {
                        None => Ok(def),
                        Some(v) => num_of(v).ok_or_else(|| format!("entities[{ei}].{k} must be a number")),
                    }
                };
                match norm(ty).as_str() {
                    "point" | "pt" => {
                        sk.add_point(num_k("x", 0.0)?, num_k("y", 0.0)?, cons);
                    }
                    "line" | "segment" => {
                        sk.add_line(
                            num_k("x1", 0.0)?,
                            num_k("y1", 0.0)?,
                            num_k("x2", 0.1)?,
                            num_k("y2", 0.0)?,
                            cons,
                        );
                    }
                    "circle" => {
                        let r = num_k("r", num_k("radius", 0.05)?)?;
                        sk.add_circle(num_k("cx", 0.0)?, num_k("cy", 0.0)?, r, cons);
                    }
                    "arc" => {
                        let r = num_k("r", num_k("radius", 0.05)?)?;
                        let sa = if let Some(v) = o.get("start_deg").and_then(num_of) {
                            v.to_radians()
                        } else {
                            num_k("start_angle", 0.0)?
                        };
                        let ea = if let Some(v) = o.get("end_deg").and_then(num_of) {
                            v.to_radians()
                        } else {
                            num_k("end_angle", std::f64::consts::FRAC_PI_2)?
                        };
                        sk.add_arc(num_k("cx", 0.0)?, num_k("cy", 0.0)?, r, sa, ea, cons);
                    }
                    "rect" | "rectangle" => {
                        sk.add_rect(
                            num_k("x", 0.0)?,
                            num_k("y", 0.0)?,
                            num_k("w", num_k("width", 0.1)?)?,
                            num_k("h", num_k("height", 0.1)?)?,
                            cons,
                        );
                    }
                    "polygon" | "regularpolygon" => {
                        let r = num_k("r", num_k("radius", 0.05)?)?;
                        let sides = o.get("sides").and_then(num_of).map(|x| x.max(3.0) as u32).unwrap_or(6);
                        let rot = if let Some(d) = o.get("rotation_deg").and_then(num_of) {
                            d.to_radians()
                        } else {
                            num_k("rotation", 0.0)?
                        };
                        sk.add_regular_polygon(num_k("cx", 0.0)?, num_k("cy", 0.0)?, r, sides, rot, cons);
                    }
                    "spline" => {
                        let pts_arr = o
                            .get("points")
                            .and_then(|x| x.as_array())
                            .ok_or_else(|| format!("entities[{ei}] spline requires 'points' [[x, y], ...]"))?;
                        let mut pts = Vec::with_capacity(pts_arr.len());
                        for pt in pts_arr {
                            let pa = pt.as_array().ok_or("spline point must be [x, y]")?;
                            if pa.len() < 2 {
                                return Err("spline point must have [x, y]".into());
                            }
                            pts.push([
                                num_of(&pa[0]).ok_or("spline x must be a number")?,
                                num_of(&pa[1]).ok_or("spline y must be a number")?,
                            ]);
                        }
                        let closed = o.get("closed").and_then(params::bool_of).unwrap_or(false);
                        sk.add_spline(pts, closed, cons);
                    }
                    other => {
                        return Err(format!(
                            "unknown sketch entity type '{other}'; use point, line, circle, arc, rect, polygon, or spline"
                        ));
                    }
                }
            }
        }

        let entity_ids: Vec<u32> = sk.entities.iter().map(|e| e.id.0).collect();
        let closed_loops = extract_closed_loops(&sk, 24).len();
        let sk_id = part.add_sketch(sk);

        let out = json!({
            "assembly": asm_name,
            "part_id": part_id,
            "sketch_id": sk_id,
            "name": sk_name,
            "entity_count": entity_ids.len(),
            "entity_ids": entity_ids,
            "closed_loops": closed_loops,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_sketch_constraint(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
        let asm_name = p.assemblies[asm_idx].name.clone();
        let part = &mut p.assemblies[asm_idx].parts[part_idx];
        let part_id = part.id.clone();

        let sk_id = match u_arg(a, "sketch_id")? {
            Some(id) => id as u32,
            None => match part.sketches.len() {
                0 => return Err(format!("part '{part_id}' has no sketches; call cad_create_sketch first")),
                1 => part.sketches[0].id,
                _ => {
                    let ids: Vec<String> = part.sketches.iter().map(|s| s.id.to_string()).collect();
                    return Err(format!("part '{part_id}' has multiple sketches ({}); specify 'sketch_id'", ids.join(", ")));
                }
            },
        };

        let sk = part
            .sketches
            .iter_mut()
            .find(|s| s.id == sk_id)
            .ok_or_else(|| format!("part '{part_id}' has no sketch_id {sk_id}"))?;

        if let Some(pmap) = arg(a, "params").and_then(|v| v.as_object()) {
            for (k, v) in pmap {
                let val = num_of(v).ok_or_else(|| format!("sketch param '{k}' must be a finite number"))?;
                sk.set_param(k.clone(), val);
            }
        }

        let mut raw_list: Vec<&Json> = Vec::new();
        if let Some(arr) = arg(a, "constraints").and_then(|v| v.as_array()) {
            raw_list.extend(arr.iter());
        }
        if let Some(single) = arg(a, "constraint") {
            raw_list.push(single);
        }

        let mut added = 0usize;
        for (ci, cv) in raw_list.iter().enumerate() {
            let o = cv
                .as_object()
                .ok_or_else(|| format!("constraints[{ci}] must be an object with 'type'"))?;
            let ty = o
                .get("type")
                .or_else(|| o.get("kind"))
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("constraints[{ci}] missing 'type'"))?;
            let ent_k = |k: &str| -> Result<EntityId, String> {
                o.get(k)
                    .and_then(num_of)
                    .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                    .map(|x| EntityId(x as u32))
                    .ok_or_else(|| format!("constraints[{ci}] ({ty}) missing integer '{k}'"))
            };
            let pt_k = |k: &str| -> Result<PointRef, String> {
                parse_point_ref(
                    o.get(k)
                        .ok_or_else(|| format!("constraints[{ci}] ({ty}) missing PointRef '{k}'"))?,
                )
            };
            let dim_k = |k: &str| -> Result<DimValue, String> {
                let v = o
                    .get(k)
                    .ok_or_else(|| format!("constraints[{ci}] ({ty}) missing '{k}'"))?;
                parse_dim_value(v, &sk.params)
            };

            let c = match norm(ty).as_str() {
                "fixed" => SketchConstraint::Fixed {
                    target: pt_k("target")?,
                    x: o.get("x").and_then(num_of).ok_or("Fixed missing number 'x'")?,
                    y: o.get("y").and_then(num_of).ok_or("Fixed missing number 'y'")?,
                },
                "coincident" => SketchConstraint::Coincident { a: pt_k("a")?, b: pt_k("b")? },
                "horizontal" => SketchConstraint::Horizontal { entity: ent_k("entity")? },
                "vertical" => SketchConstraint::Vertical { entity: ent_k("entity")? },
                "parallel" => SketchConstraint::Parallel { a: ent_k("a")?, b: ent_k("b")? },
                "perpendicular" => SketchConstraint::Perpendicular { a: ent_k("a")?, b: ent_k("b")? },
                "tangent" => SketchConstraint::Tangent { a: ent_k("a")?, b: ent_k("b")? },
                "concentric" => SketchConstraint::Concentric { a: ent_k("a")?, b: ent_k("b")? },
                "equal" => SketchConstraint::Equal { a: ent_k("a")?, b: ent_k("b")? },
                "midpoint" => SketchConstraint::Midpoint { point: pt_k("point")?, line: ent_k("line")? },
                "symmetric" => SketchConstraint::Symmetric {
                    a: pt_k("a")?,
                    b: pt_k("b")?,
                    axis_line: ent_k("axis_line")?,
                },
                "distance" => SketchConstraint::Distance { a: pt_k("a")?, b: pt_k("b")?, value: dim_k("value")? },
                "horizontaldist" | "hdist" => {
                    SketchConstraint::HorizontalDist { a: pt_k("a")?, b: pt_k("b")?, value: dim_k("value")? }
                }
                "verticaldist" | "vdist" => {
                    SketchConstraint::VerticalDist { a: pt_k("a")?, b: pt_k("b")?, value: dim_k("value")? }
                }
                "length" => SketchConstraint::Length { entity: ent_k("entity")?, value: dim_k("value")? },
                "radius" => SketchConstraint::Radius { entity: ent_k("entity")?, value: dim_k("value")? },
                "diameter" => SketchConstraint::Diameter { entity: ent_k("entity")?, value: dim_k("value")? },
                "angledeg" | "angle" => {
                    SketchConstraint::AngleDeg { a: ent_k("a")?, b: ent_k("b")?, value: dim_k("value")? }
                }
                other => {
                    return Err(format!(
                        "unknown constraint type '{other}'; valid: Fixed, Coincident, Horizontal, Vertical, Parallel, Perpendicular, Tangent, Concentric, Equal, Midpoint, Symmetric, Distance, HorizontalDist, VerticalDist, Length, Radius, Diameter, AngleDeg"
                    ));
                }
            };
            sk.add_constraint(c);
            added += 1;
        }

        let max_iters = u_arg(a, "max_iters")?.unwrap_or(100).max(1);
        let tol = f_arg(a, "tol")?.unwrap_or(1e-9).max(1e-15);
        let report = solve_sketch(sk, max_iters, tol);

        let out = json!({
            "assembly": asm_name,
            "part_id": part_id,
            "sketch_id": sk_id,
            "constraints_added": added,
            "total_constraints": sk.constraints.len(),
            "solve_report": report,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_add_feature(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_or_create_assembly_idx(p, s_arg(a, "assembly"))?;
        let part_idx = find_or_create_part_idx(&mut p.assemblies[asm_idx], s_arg(a, "part"))?;
        let asm_name = p.assemblies[asm_idx].name.clone();
        let kind_str = s_arg(a, "kind").ok_or("missing 'kind'")?;
        let empty_map = Map::new();
        let po = arg(a, "params").and_then(|v| v.as_object()).unwrap_or(&empty_map);

        // Pre-clone boolean target part if Boolean feature references another part in same assembly.
        let bool_target_part: Option<CadPart> = if norm(kind_str) == "boolean" {
            let tname = po
                .get("target_part")
                .and_then(|v| v.as_str())
                .ok_or("Boolean feature requires params.target_part (part id in same assembly)")?;
            let tidx = find_part_idx(&p.assemblies[asm_idx], Some(tname))?;
            Some(p.assemblies[asm_idx].parts[tidx].clone())
        } else {
            None
        };

        // Resolve density from material before mutably borrowing assembly.
        let mat_id_opt = p.assemblies[asm_idx].parts[part_idx].material_id.clone();
        let mat_density = mat_id_opt
            .as_deref()
            .and_then(|id| crate::materials::find_material(&p.materials, id))
            .map(|m| m.rho.eval(&crate::materials::MaterialState::default(), &p.tables))
            .filter(|r| r.is_finite() && *r > 0.0);
        let density = f_arg(a, "density")?.or(mat_density).unwrap_or(7850.0);

        let part = &mut p.assemblies[asm_idx].parts[part_idx];
        let part_id = part.id.clone();

        if let Some(pp) = arg(a, "part_params").and_then(|v| v.as_object()) {
            for (k, v) in pp {
                let val = num_of(v).ok_or_else(|| format!("part_params.{k} must be a finite number"))?;
                part.add_param(CadParam::new(k.clone(), val, "m"));
            }
        }

        let known_params: BTreeMap<String, f64> =
            part.parameters.iter().map(|(k, pr)| (k.clone(), pr.value)).collect();

        let default_op = if part.features.is_empty() {
            FeatureOp::NewBody
        } else {
            FeatureOp::Add
        };
        let op = match s_arg(a, "op") {
            None => default_op,
            Some(s) => match norm(s).as_str() {
                "add" | "union" => FeatureOp::Add,
                "cut" | "subtract" => FeatureOp::Cut,
                "intersect" => FeatureOp::Intersect,
                "newbody" | "new" => FeatureOp::NewBody,
                _ => return Err(format!("unknown op '{s}'; use Add, Cut, Intersect, or NewBody")),
            },
        };

        let sketch_id_arg = || -> Result<u32, String> {
            if let Some(v) = po.get("sketch_id").or_else(|| po.get("profile_sketch_id")).and_then(num_of) {
                return Ok(v as u32);
            }
            if part.sketches.len() == 1 {
                return Ok(part.sketches[0].id);
            }
            Err("missing params.sketch_id".into())
        };

        let feat_kind = match norm(kind_str).as_str() {
            "extrude" => CadFeatureKind::Extrude {
                sketch_id: sketch_id_arg()?,
                depth: parse_dim_opt(po, "depth", 0.05, &known_params)?,
                symmetric: po.get("symmetric").and_then(params::bool_of).unwrap_or(false),
                draft_deg: po.get("draft_deg").and_then(num_of).unwrap_or(0.0),
                op,
            },
            "revolve" => CadFeatureKind::Revolve {
                sketch_id: sketch_id_arg()?,
                axis_origin: parse_vec3_opt(po, "axis_origin", [0.0; 3])?,
                axis_dir: parse_vec3_opt(po, "axis_dir", [0.0, 1.0, 0.0])?,
                angle_deg: parse_dim_opt(po, "angle_deg", 360.0, &known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(32),
                op,
            },
            "sweep" => {
                let pts_arr = po
                    .get("path_pts")
                    .and_then(|v| v.as_array())
                    .ok_or("Sweep requires params.path_pts [[x, y, z], ...]")?;
                let mut path_pts = Vec::with_capacity(pts_arr.len());
                for pt in pts_arr {
                    path_pts.push(params::vec3_of(pt).ok_or("Sweep path_pts entry must be [x, y, z]")?);
                }
                CadFeatureKind::Sweep {
                    profile_sketch_id: sketch_id_arg()?,
                    path_pts,
                    op,
                }
            }
            "loft" => {
                let prof_arr = po
                    .get("profiles")
                    .and_then(|v| v.as_array())
                    .ok_or("Loft requires params.profiles [[offset_m, sketch_id], ...]")?;
                let mut profiles = Vec::with_capacity(prof_arr.len());
                for item in prof_arr {
                    if let Some(pair) = item.as_array()
                        && pair.len() >= 2
                    {
                        let off = num_of(&pair[0]).ok_or("Loft profile offset must be a number")?;
                        let sid = num_of(&pair[1]).ok_or("Loft profile sketch_id must be an integer")? as u32;
                        profiles.push((off, sid));
                    } else if let Some(mo) = item.as_object() {
                        let off = mo.get("offset").and_then(num_of).ok_or("Loft profile missing 'offset'")?;
                        let sid = mo.get("sketch_id").and_then(num_of).ok_or("Loft profile missing 'sketch_id'")? as u32;
                        profiles.push((off, sid));
                    } else {
                        return Err("Loft profiles item must be [offset_m, sketch_id] or {offset, sketch_id}".into());
                    }
                }
                CadFeatureKind::Loft { profiles, op }
            }
            "box" | "primitivebox" => {
                let size = match po.get("size").and_then(|v| v.as_array()) {
                    Some(arr) if arr.len() == 3 => [
                        parse_dim_value(&arr[0], &known_params)?,
                        parse_dim_value(&arr[1], &known_params)?,
                        parse_dim_value(&arr[2], &known_params)?,
                    ],
                    None => [
                        parse_dim_opt(po, "sx", 0.1, &known_params)?,
                        parse_dim_opt(po, "sy", 0.1, &known_params)?,
                        parse_dim_opt(po, "sz", 0.1, &known_params)?,
                    ],
                    _ => return Err("Box params.size must be a 3-element array [sx, sy, sz]".into()),
                };
                CadFeatureKind::PrimitiveBox {
                    center: parse_vec3_opt(po, "center", [0.0; 3])?,
                    size,
                    op,
                }
            }
            "cylinder" | "primitivecylinder" => CadFeatureKind::PrimitiveCylinder {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                axis: parse_vec3_opt(po, "axis", [0.0, 0.0, 1.0])?,
                radius: parse_dim_opt(po, "radius", 0.05, &known_params)?,
                height: parse_dim_opt(po, "height", 0.1, &known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(32),
                op,
            },
            "sphere" | "primitivesphere" => CadFeatureKind::PrimitiveSphere {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                radius: parse_dim_opt(po, "radius", 0.05, &known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(24),
                op,
            },
            "cone" | "primitivecone" => CadFeatureKind::PrimitiveCone {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                axis: parse_vec3_opt(po, "axis", [0.0, 0.0, 1.0])?,
                radius_bottom: parse_dim_opt(po, "radius_bottom", 0.05, &known_params)?,
                radius_top: parse_dim_opt(po, "radius_top", 0.02, &known_params)?,
                height: parse_dim_opt(po, "height", 0.1, &known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(32),
                op,
            },
            "shell" => CadFeatureKind::Shell {
                thickness: parse_dim_opt(po, "thickness", 0.005, &known_params)?,
                open_faces: parse_entity_id_list(po, "open_faces", omp_cad::CadEntityKind::Face)?,
            },
            "fillet" => CadFeatureKind::Fillet {
                edge_ids: parse_entity_id_list(po, "edge_ids", omp_cad::CadEntityKind::Edge)?,
                radius: parse_dim_opt(po, "radius", 0.003, &known_params)?,
            },
            "chamfer" => CadFeatureKind::Chamfer {
                edge_ids: parse_entity_id_list(po, "edge_ids", omp_cad::CadEntityKind::Edge)?,
                distance: parse_dim_opt(po, "distance", 0.003, &known_params)?,
            },
            "linearpattern" => CadFeatureKind::LinearPattern {
                dir: parse_vec3_opt(po, "dir", [1.0, 0.0, 0.0])?,
                count: po.get("count").and_then(num_of).map(|x| x.max(1.0) as usize).unwrap_or(2),
                spacing: parse_dim_opt(po, "spacing", 0.1, &known_params)?,
            },
            "circularpattern" => CadFeatureKind::CircularPattern {
                axis_origin: parse_vec3_opt(po, "axis_origin", [0.0; 3])?,
                axis_dir: parse_vec3_opt(po, "axis_dir", [0.0, 0.0, 1.0])?,
                count: po.get("count").and_then(num_of).map(|x| x.max(1.0) as usize).unwrap_or(4),
                total_angle_deg: po.get("total_angle_deg").and_then(num_of).unwrap_or(360.0),
            },
            "mirror" => CadFeatureKind::Mirror {
                plane_origin: parse_vec3_opt(po, "plane_origin", [0.0; 3])?,
                plane_normal: parse_vec3_opt(po, "plane_normal", [1.0, 0.0, 0.0])?,
            },
            "hole" => CadFeatureKind::Hole {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                axis: parse_vec3_opt(po, "axis", [0.0, 0.0, -1.0])?,
                diameter: parse_dim_opt(po, "diameter", 0.01, &known_params)?,
                depth: parse_dim_opt(po, "depth", 0.05, &known_params)?,
            },
            "boolean" => {
                let bop_s = po.get("bool_op").or_else(|| po.get("op")).and_then(|v| v.as_str()).unwrap_or("subtract");
                let bop = match norm(bop_s).as_str() {
                    "union" | "add" => BoolOp::Union,
                    "subtract" | "cut" | "difference" => BoolOp::Subtract,
                    "intersect" => BoolOp::Intersect,
                    _ => return Err(format!("unknown bool_op '{bop_s}'; use Union, Subtract, or Intersect")),
                };
                let target_p = bool_target_part.ok_or("Boolean missing target_part")?;
                CadFeatureKind::Boolean {
                    op: bop,
                    target: BooleanTarget::Part(Box::new(target_p)),
                }
            }
            other => {
                return Err(format!(
                    "unknown CAD feature kind '{other}'; valid: Extrude, Revolve, Sweep, Loft, Box, Cylinder, Sphere, Cone, Shell, Fillet, Chamfer, LinearPattern, CircularPattern, Mirror, Hole, Boolean"
                ));
            }
        };

        let feat_name = s_arg(a, "name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{kind_str}_{}", part.features.len() + 1));

        let feat_id = part.add_feature(feat_name.clone(), feat_kind);
        let solid = evaluate_part(part, &BTreeMap::new())?;
        let mp = compute_mass_props(&solid, density);

        let faces: Vec<Json> = solid
            .faces
            .iter()
            .take(24)
            .map(|f| {
                json!({
                    "id": format!("{}:{}", f.id.feature_id, f.id.tag),
                    "area_m2": f.area,
                    "normal": f.normal,
                    "centroid": f.centroid,
                })
            })
            .collect();
        let edges: Vec<Json> = solid
            .edges
            .iter()
            .take(16)
            .map(|e| {
                json!({
                    "id": format!("{}:{}", e.id.feature_id, e.id.tag),
                    "length_m": e.length,
                })
            })
            .collect();

        let out = json!({
            "assembly": asm_name,
            "part_id": part_id,
            "feature_id": feat_id,
            "feature_name": feat_name,
            "verts": solid.verts.len(),
            "tris": solid.tris.len(),
            "face_count": solid.faces.len(),
            "edge_count": solid.edges.len(),
            "faces": faces,
            "edges": edges,
            "bbox": {"min": solid.bbox.0, "max": solid.bbox.1},
            "density_kg_m3": density,
            "mass_props": mp,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_import_assembly(p: &mut Project, a: &Json) -> Result<String, String> {
        let path_str = s_arg(a, "path").ok_or("missing 'path'")?;
        let path = Path::new(path_str);
        if !path.is_file() {
            return Err(format!("file not found: {}", path.display()));
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported");
        let ext = s_arg(a, "format")
            .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
            .unwrap_or_else(|| {
                path.extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
            });
        let fixed_single = b_arg(a, "fixed")?.unwrap_or(false);

        let mut asm = match ext.as_str() {
            "urdf" => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
                import_urdf(&text)?
            }
            "mjcf" => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
                mjcf_to_assembly(&import_mjcf_str(&text)?)
            }
            "xml" => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
                if is_mjcf_xml(&text) {
                    mjcf_to_assembly(&import_mjcf_str(&text)?)
                } else {
                    import_urdf(&text)?
                }
            }
            "3mf" => {
                let bytes = std::fs::read(path).map_err(|e| format!("read error: {e}"))?;
                import_3mf(&bytes)?
            }
            "stl" => {
                let bytes = std::fs::read(path).map_err(|e| format!("read error: {e}"))?;
                let solid = import_stl(&bytes)?;
                wrap_solid_as_assembly(stem, solid, "stl_mesh", fixed_single)
            }
            "step" | "stp" => {
                crate::geom::solidcraft_bridge::import_step_to_assembly(
                    &path.to_string_lossy(),
                    stem,
                    None,
                )?
            }
            "obj" => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
                let solid = import_obj(&text)?;
                wrap_solid_as_assembly(stem, solid, "obj_mesh", fixed_single)
            }
            other => {
                return Err(format!(
                    "unsupported CAD assembly format '{other}'; supported: step, stp, urdf, 3mf, stl, obj"
                ));
            }
        };

        let wanted_name = s_arg(a, "name").unwrap_or(&asm.name);
        asm.name = unique_asm_name(p, wanted_name);

        let (bmin, bmax) = assembly_bbox(&asm);
        let parts_summary: Vec<Json> = asm
            .parts
            .iter()
            .map(|pt| json!({"id": pt.id, "name": pt.name, "features": pt.features.len()}))
            .collect();
        let inst_summary: Vec<Json> = asm
            .instances
            .iter()
            .map(|i| json!({"id": i.id, "part_id": i.part_id, "fixed": i.fixed, "pos": i.transform.pos}))
            .collect();
        let joint_summary: Vec<Json> = asm
            .joints
            .iter()
            .map(|j| json!({"id": j.id, "kind": j.kind.omp_kind(), "part_a": j.part_a, "part_b": j.part_b}))
            .collect();
        let asm_name = asm.name.clone();
        p.assemblies.push(asm);

        let out = json!({
            "assembly": asm_name,
            "format": ext,
            "parts": parts_summary,
            "instances": inst_summary,
            "joints": joint_summary,
            "bbox": {"min": bmin, "max": bmax},
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    fn wrap_solid_as_assembly(stem: &str, solid: EvaluatedSolid, tag: &str, fixed: bool) -> AssemblyAsset {
        let mut asm = AssemblyAsset::new(stem);
        let mut part = CadPart::new(stem, stem);
        part.add_feature(
            tag,
            CadFeatureKind::ImportedMesh {
                verts: solid.verts,
                tris: solid.tris,
                tag: tag.to_string(),
            },
        );
        asm.parts.push(part);
        asm.instances.push(PartInstance {
            id: stem.to_string(),
            name: stem.to_string(),
            part_id: stem.to_string(),
            transform: Transform3D::identity(),
            fixed,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });
        asm
    }

    fn assembly_bbox(asm: &AssemblyAsset) -> ([f64; 3], [f64; 3]) {
        let mut solids: HashMap<&str, EvaluatedSolid> = HashMap::new();
        for pt in &asm.parts {
            if let Ok(s) = evaluate_part(pt, &BTreeMap::new()) {
                solids.insert(pt.id.as_str(), s);
            }
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for inst in &asm.instances {
            if let Some(s) = solids.get(inst.part_id.as_str()) {
                for &v in &s.verts {
                    let w = inst.transform.transform_point(v);
                    any = true;
                    for k in 0..3 {
                        lo[k] = lo[k].min(w[k]);
                        hi[k] = hi[k].max(w[k]);
                    }
                }
            }
        }
        if any { (lo, hi) } else { ([0.0; 3], [0.0; 3]) }
    }

    pub(super) fn cad_define_joint(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let asm = &mut p.assemblies[asm_idx];

        let part_b = s_arg(a, "part_b").ok_or("missing 'part_b'")?.trim().to_string();
        if !asm.instances.iter().any(|i| i.id == part_b) {
            let ids: Vec<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
            return Err(format!("unknown instance part_b '{part_b}' (instances: {})", ids.join(", ")));
        }
        let part_a = s_arg(a, "part_a")
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("ground") && !s.eq_ignore_ascii_case("world"))
            .map(str::to_string);
        if let Some(ref pa) = part_a
            && !asm.instances.iter().any(|i| i.id == *pa)
        {
            let ids: Vec<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
            return Err(format!("unknown instance part_a '{pa}' (instances: {})", ids.join(", ")));
        }

        let kind_s = s_arg(a, "kind").ok_or("missing 'kind'")?;
        let kind = match norm(kind_s).as_str() {
            "fixed" | "fixedjoint" => JointKind::Fixed,
            "revolute" | "hinge" => JointKind::Revolute,
            "prismatic" | "slider" => JointKind::Prismatic,
            "cylindrical" => JointKind::Cylindrical,
            "spherical" | "ball" => JointKind::Spherical,
            "planar" => JointKind::Planar,
            "revprismatic" | "revoluteprismatic" => JointKind::RevPrismatic,
            "pointonline" | "pointline" => JointKind::PointOnLine,
            "pointonplane" | "pointplane" => JointKind::PointOnPlane,
            "parallel" => JointKind::Parallel,
            "orthogonal" => JointKind::Orthogonal,
            "distance" | "distancez" => JointKind::Distance {
                distance: f_arg(a, "distance")?.unwrap_or(0.0),
            },
            "universal" | "cardan" => JointKind::Universal,
            "screw" => JointKind::Screw {
                pitch: f_arg(a, "pitch")?.unwrap_or(0.01),
            },
            "gear" | "gear3d" => JointKind::Gear {
                ratio: f_arg(a, "ratio")?.unwrap_or(1.0),
                radius_a: f_arg(a, "radius_a")?,
                radius_b: f_arg(a, "radius_b")?,
            },
            "rackpinion" => JointKind::RackPinion {
                radius: f_arg(a, "radius")?.unwrap_or(0.05),
            },
            "generic6dof" | "generic" | "genericjoint" => {
                let parse_b3 = |k: &str, def: [bool; 3]| -> Result<[bool; 3], String> {
                    match arg(a, k) {
                        None => Ok(def),
                        Some(v) => {
                            let arr = v.as_array().ok_or_else(|| format!("'{k}' must be [bool, bool, bool]"))?;
                            if arr.len() != 3 {
                                return Err(format!("'{k}' must have 3 booleans"));
                            }
                            Ok([
                                params::bool_of(&arr[0]).ok_or("expected bool")?,
                                params::bool_of(&arr[1]).ok_or("expected bool")?,
                                params::bool_of(&arr[2]).ok_or("expected bool")?,
                            ])
                        }
                    }
                };
                JointKind::Generic6Dof {
                    lock_t: parse_b3("lock_t", [true, true, true])?,
                    lock_r: parse_b3("lock_r", [false, false, false])?,
                }
            }
            other => {
                return Err(format!(
                    "unknown joint kind '{other}'; valid: Fixed, Revolute, Prismatic, Cylindrical, Spherical, Planar, RevPrismatic, PointOnLine, PointOnPlane, Parallel, Orthogonal, Distance, Universal, Screw, Gear, RackPinion, Generic6Dof"
                ));
            }
        };

        let frame_origin = arg(a, "frame_origin").and_then(params::vec3_of).unwrap_or([0.0; 3]);
        let axis = arg(a, "axis").and_then(params::vec3_of).unwrap_or([0.0, 0.0, 1.0]);
        let axis_b = arg(a, "axis_b").and_then(params::vec3_of);
        let limits = match arg(a, "limits") {
            None => None,
            Some(v) => {
                let arr = v.as_array().ok_or("'limits' must be [min, max]")?;
                if arr.len() != 2 {
                    return Err("'limits' must have 2 numbers [min, max]".into());
                }
                let lo = num_of(&arr[0]).ok_or("limits[0] must be a number")?;
                let hi = num_of(&arr[1]).ok_or("limits[1] must be a number")?;
                Some([lo, hi])
            }
        };
        let motor = match arg(a, "motor") {
            None => None,
            Some(v) => {
                let mo = v.as_object().ok_or("'motor' must be an object {kind, mode, value}")?;
                let mk_s = mo.get("kind").and_then(|x| x.as_str()).unwrap_or("rotational");
                let mk = match norm(mk_s).as_str() {
                    "rotational" | "rot" | "motorrot" => JointMotorKind::Rotational,
                    "linear" | "lin" | "motorlin" => JointMotorKind::Linear,
                    _ => return Err(format!("unknown motor.kind '{mk_s}'; use rotational or linear")),
                };
                let mode = mo
                    .get("mode")
                    .and_then(|x| x.as_str())
                    .unwrap_or(if mk == JointMotorKind::Rotational { "Speed" } else { "Position" })
                    .to_string();
                let value = mo.get("value").and_then(num_of).unwrap_or(0.0);
                Some(JointMotorSpec { kind: mk, mode, value })
            }
        };

        let jid = s_arg(a, "id")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("joint_{}", asm.joints.len() + 1));
        let jname = s_arg(a, "name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| jid.clone());

        let dof_removed = kind.dof_removed();
        let omp_kind = kind.omp_kind();
        let joint = AssemblyJoint {
            id: jid.clone(),
            name: jname.clone(),
            kind,
            part_a,
            part_b,
            frame_origin,
            axis,
            axis_b,
            limits,
            motor,
            offset_param: s_arg(a, "offset_param").map(str::to_string),
            source_mate: format!("mcp:{kind_s}"),
        };

        if let Some(existing) = asm.joints.iter_mut().find(|j| j.id == jid) {
            *existing = joint;
        } else {
            asm.joints.push(joint);
        }

        let out = json!({
            "assembly": asm.name,
            "joint_id": jid,
            "name": jname,
            "omp_kind": omp_kind,
            "dof_removed": dof_removed,
            "total_joints": asm.joints.len(),
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_migrate_assembly_joints(p: &Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let asm = &p.assemblies[asm_idx];
        let report = migrate_joints(asm);
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
    }

    pub(super) fn cad_expose_parameter(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
        let param_name = s_arg(a, "param_name").ok_or("missing 'param_name'")?.trim().to_string();
        let exposed_name = s_arg(a, "exposed_name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&param_name)
            .to_string();

        let (part_id, val, unit, min_v, max_v) = {
            let part = &mut p.assemblies[asm_idx].parts[part_idx];
            let existing_p = part.parameters.get(&param_name).cloned();
            let sketch_val = part.sketches.iter().find_map(|s| s.params.get(&param_name).copied());
            let val = match f_arg(a, "value")? {
                Some(v) => v,
                None => existing_p
                    .as_ref()
                    .map(|pr| pr.value)
                    .or(sketch_val)
                    .ok_or_else(|| {
                        format!(
                            "parameter '{param_name}' not found on part '{}' or its sketches; pass 'value'",
                            part.id
                        )
                    })?,
            };
            let unit = s_arg(a, "unit")
                .map(str::to_string)
                .or_else(|| existing_p.as_ref().map(|pr| pr.unit.clone()))
                .unwrap_or_else(|| "m".into());
            let min_v = f_arg(a, "min")?.or_else(|| existing_p.as_ref().and_then(|pr| pr.min));
            let max_v = f_arg(a, "max")?.or_else(|| existing_p.as_ref().and_then(|pr| pr.max));

            part.parameters.insert(
                param_name.clone(),
                CadParam {
                    name: param_name.clone(),
                    value: val,
                    unit: unit.clone(),
                    min: min_v,
                    max: max_v,
                    exposed_to_omp: true,
                },
            );
            (part.id.clone(), val, unit, min_v, max_v)
        };

        let exposed = ExposedCadParam {
            name: exposed_name.clone(),
            part_id: part_id.clone(),
            param_name: param_name.clone(),
            value: val,
            unit: unit.clone(),
            min: min_v,
            max: max_v,
        };
        let asm = &mut p.assemblies[asm_idx];
        if let Some(ex) = asm.exposed_params.iter_mut().find(|e| e.name == exposed_name) {
            *ex = exposed;
        } else {
            asm.exposed_params.push(exposed);
        }
        let asm_name = asm.name.clone();

        // Mirror into Project::cases.params so sweeps, opt, and UQ can drive it directly.
        let n_cases = p.cases.cases.len().max(1);
        if let Some(cp) = p.cases.params.iter_mut().find(|cp| cp.name == exposed_name) {
            cp.unit = unit.clone();
            if cp.values.is_empty() {
                cp.values = vec![val; n_cases];
            } else {
                cp.values[0] = val;
            }
        } else {
            p.cases.params.push(CaseParam {
                name: exposed_name.clone(),
                unit: unit.clone(),
                description: format!("CAD {asm_name}/{part_id}.{param_name}"),
                values: vec![val; n_cases],
            });
        }

        let out = json!({
            "assembly": asm_name,
            "part_id": part_id,
            "param_name": param_name,
            "exposed_name": exposed_name,
            "value": val,
            "unit": unit,
            "min": min_v,
            "max": max_v,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_assign_material(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let mat_q = s_arg(a, "material").ok_or("missing 'material'")?;
        let mat = crate::materials::find_material(&p.materials, mat_q).ok_or_else(|| {
            let sample: Vec<String> = crate::materials::library_materials()
                .iter()
                .take(10)
                .map(|m| m.id.clone())
                .collect();
            format!("unknown material '{mat_q}'; examples: {}", sample.join(", "))
        })?;
        // Ensure material is registered in Project::materials so project stays self-contained.
        // (a material of an installed package brings the tables it refers to)
        crate::materials::adopt_library_material(&mut p.materials, &mut p.tables, &mat);

        let part_q = s_arg(a, "part");
        let inst_q = s_arg(a, "instance");
        if part_q.is_none() && inst_q.is_none() {
            return Err("specify 'part' and/or 'instance' to assign material to".into());
        }

        let mut target_names: Vec<String> = Vec::new();
        let asm_name = p.assemblies[asm_idx].name.clone();

        if let Some(pq) = part_q {
            let pidx = find_part_idx(&p.assemblies[asm_idx], Some(pq))?;
            let part = &mut p.assemblies[asm_idx].parts[pidx];
            part.material_id = Some(mat.id.clone());
            target_names.push(part.id.clone());
            target_names.push(part.name.clone());
        }
        if let Some(iq) = inst_q {
            let inst = p.assemblies[asm_idx]
                .instances
                .iter_mut()
                .find(|i| i.id == iq || i.name.eq_ignore_ascii_case(iq))
                .ok_or_else(|| format!("assembly '{asm_name}' has no instance '{iq}'"))?;
            inst.material_override = Some(mat.id.clone());
            target_names.push(inst.id.clone());
            target_names.push(inst.name.clone());
        }

        let t_k = f_arg(a, "temperature_k")?.unwrap_or(crate::materials::T_REF_K);
        let state = crate::materials::MaterialState::at_temp_k(t_k);
        let resolved = mat.resolve(&state, &p.tables);

        let mut synced = Vec::new();
        if b_arg(a, "sync_components")?.unwrap_or(true) {
            let tables_clone = p.tables.clone();
            for comp in &mut p.components {
                if target_names.iter().any(|tn| comp.name.eq_ignore_ascii_case(tn)) {
                    crate::materials::apply_material_to_component_params(
                        &mat,
                        &state,
                        &tables_clone,
                        &comp.kind,
                        &mut comp.params,
                    );
                    synced.push(comp.name.clone());
                }
            }
        }

        let out = json!({
            "assembly": asm_name,
            "material_id": mat.id,
            "material_name": mat.name,
            "temperature_k": t_k,
            "rho_kg_m3": resolved.rho,
            "youngs_pa": resolved.youngs,
            "poisson": resolved.poisson,
            "k_th_w_mk": resolved.k_th,
            "synced_components": synced,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    fn json_to_omp_value(pd: &ParamDef, v: &Json) -> Result<Value, String> {
        if matches!(pd.kind, library::ParamKind::Func(_, _))
            && let Ok(spec) = serde_json::from_value::<FnSpec>(v.clone())
        {
            return Ok(Value::Func(spec));
        }
        parse_value(pd, v)
    }

    pub(super) fn convert_assembly_to_project_inner(
        asm: &AssemblyAsset,
        p: &mut Project,
        default_density: f64,
        clear_existing: bool,
        arrange: bool,
    ) -> Result<Json, String> {
        if clear_existing {
            p.components.clear();
            p.connections.clear();
        }

        let mut eval_solids: HashMap<&str, EvaluatedSolid> = HashMap::new();
        for part in &asm.parts {
            let solid = evaluate_part(part, &BTreeMap::new()).unwrap_or_else(|_| EvaluatedSolid::empty());
            eval_solids.insert(part.id.as_str(), solid);
        }

        let state = crate::materials::MaterialState::default();
        let tables_snap = p.tables.clone();
        let mats_snap = p.materials.clone();

        let mut inst_to_comp: HashMap<String, u32> = HashMap::new();
        let mut bodies_created = Vec::new();

        for inst in &asm.instances {
            if inst.physics_role == PhysicsRole::Ignore {
                continue;
            }
            let part_opt = asm.part(&inst.part_id);
            let mat_id = inst
                .material_override
                .as_deref()
                .or_else(|| part_opt.and_then(|pt| pt.material_id.as_deref()));
            let mat_def = mat_id.and_then(|id| crate::materials::find_material(&mats_snap, id));
            let rho = mat_def
                .as_ref()
                .map(|m| m.rho.eval(&state, &tables_snap))
                .filter(|r| r.is_finite() && *r > 0.0)
                .unwrap_or(default_density);

            let solid = eval_solids
                .get(inst.part_id.as_str())
                .cloned()
                .unwrap_or_else(EvaluatedSolid::empty);
            let mp = compute_mass_props(&solid, rho);
            let urdf_mass = part_opt.and_then(|pt| pt.parameters.get("urdf_mass")).map(|cp| cp.value);

            let slot = free_slot(p);
            let cid = p.add("body", slot);
            let cname = unique_comp_name(p, &inst.name);
            p.rename(cid, &cname);

            // Resize default box GeometryAsset to match evaluated solid bounding box when non-empty.
            if !solid.verts.is_empty()
                && let Some(aid) = p.comp(cid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id))
                && let Some(asset) = p.geometry_mut(aid)
            {
                let (bmin, bmax) = solid.bbox;
                let sz = [
                    (bmax[0] - bmin[0]).abs().max(1e-4),
                    (bmax[1] - bmin[1]).abs().max(1e-4),
                    (bmax[2] - bmin[2]).abs().max(1e-4),
                ];
                let ctr = [
                    0.5 * (bmin[0] + bmax[0]),
                    0.5 * (bmin[1] + bmax[1]),
                    0.5 * (bmin[2] + bmax[2]),
                ];
                if let Some(f0) = asset.features.first_mut() {
                    f0.shape = crate::geom::GeomOp::Box {
                        center: crate::geom::v3_num(ctr),
                        size: crate::geom::v3_num(sz),
                        rot_deg: crate::geom::v3_num([0.0; 3]),
                    };
                }
            }

            if let Some(comp) = p.comp_mut(cid) {
                if let Some(ref m) = mat_def {
                    crate::materials::apply_material_to_component_params(
                        m,
                        &state,
                        &tables_snap,
                        "body",
                        &mut comp.params,
                    );
                } else {
                    comp.params.insert("density".into(), Value::Num(rho));
                }
                let rpy = inst.transform.to_rpy();
                comp.params.insert("pos".into(), Value::Vec3(inst.transform.pos));
                comp.params.insert(
                    "rot".into(),
                    Value::Vec3([rpy[0].to_degrees(), rpy[1].to_degrees(), rpy[2].to_degrees()]),
                );
                comp.params.insert("fixed".into(), Value::Bool(inst.fixed));
                if mp.mass > 1e-12 {
                    comp.params
                        .insert("mass_mode".into(), Value::Choice("Given mass, COM and inertia".into()));
                    comp.params.insert("mass".into(), Value::Num(mp.mass));
                    comp.params.insert("com".into(), Value::Vec3(mp.centroid));
                    comp.params.insert(
                        "inertia".into(),
                        Value::Vec3([
                            mp.inertia_com[0][0].abs().max(1e-9),
                            mp.inertia_com[1][1].abs().max(1e-9),
                            mp.inertia_com[2][2].abs().max(1e-9),
                        ]),
                    );
                    comp.params.insert(
                        "inertia_xy".into(),
                        Value::Vec3([mp.inertia_com[0][1], mp.inertia_com[0][2], mp.inertia_com[1][2]]),
                    );
                } else if let Some(um) = urdf_mass.filter(|m| *m > 0.0) {
                    comp.params
                        .insert("mass_mode".into(), Value::Choice("Given mass (scaled inertia)".into()));
                    comp.params.insert("mass".into(), Value::Num(um));
                }
            }

            inst_to_comp.insert(inst.id.clone(), cid);
            bodies_created.push(json!({
                "instance_id": inst.id,
                "comp_id": cid,
                "name": cname,
                "fixed": inst.fixed,
                "mass_kg": if mp.mass > 0.0 { mp.mass } else { urdf_mass.unwrap_or(0.0) },
                "material": mat_def.as_ref().map(|m| m.id.as_str()),
            }));
        }

        let mig = migrate_joints(asm);
        let mut joints_created = Vec::new();
        let mut motors_created = Vec::new();
        let mut connections_created = 0usize;

        for (j, mapping) in asm.joints.iter().zip(&mig.mappings) {
            let slot = free_slot(p);
            let jid = p.add(mapping.omp_kind, slot);
            let jname = unique_comp_name(p, &j.name);
            p.rename(jid, &jname);

            if let Some(def) = library::def(mapping.omp_kind)
                && let Some(comp) = p.comp_mut(jid)
            {
                for (k, v) in &mapping.params {
                    if let Some(pd) = def.param(k)
                        && let Ok(val) = json_to_omp_value(pd, v)
                    {
                        comp.params.insert(pd.key.to_string(), val);
                    }
                }
            }

            let (iface_a, iface_b) = if mapping.omp_kind == "rack_pinion" {
                ("pinion", "rack")
            } else {
                ("A", "B")
            };
            if let Some(pa) = &j.part_a
                && let Some(&ca) = inst_to_comp.get(pa)
                && p.connect((ca, "frame"), (jid, iface_a))
            {
                connections_created += 1;
            }
            if let Some(&cb) = inst_to_comp.get(&j.part_b)
                && p.connect((cb, "frame"), (jid, iface_b))
            {
                connections_created += 1;
            }
            joints_created.push(json!({
                "joint_id": j.id,
                "comp_id": jid,
                "name": jname,
                "kind": mapping.omp_kind,
            }));

            if let (Some(mkind), Some(mparams)) = (mapping.extra_motor_kind, &mapping.motor_params) {
                let mslot = free_slot(p);
                let mid = p.add(mkind, mslot);
                let mname = unique_comp_name(p, &format!("{}_motor", j.name));
                p.rename(mid, &mname);
                if let Some(mdef) = library::def(mkind)
                    && let Some(comp) = p.comp_mut(mid)
                {
                    for (k, v) in mparams {
                        if let Some(pd) = mdef.param(k)
                            && let Ok(val) = json_to_omp_value(pd, v)
                        {
                            comp.params.insert(pd.key.to_string(), val);
                        }
                    }
                }
                let (m_moving, m_fixed) = if mkind == "motor_lin" {
                    ("slider", "guide")
                } else {
                    ("rotor", "stator")
                };
                if let Some(&cb) = inst_to_comp.get(&j.part_b)
                    && p.connect((cb, "frame"), (mid, m_moving))
                {
                    connections_created += 1;
                }
                if let Some(pa) = &j.part_a
                    && let Some(&ca) = inst_to_comp.get(pa)
                    && p.connect((ca, "frame"), (mid, m_fixed))
                {
                    connections_created += 1;
                }
                motors_created.push(json!({
                    "joint_id": j.id,
                    "comp_id": mid,
                    "name": mname,
                    "kind": mkind,
                }));
            }
        }

        if arrange && !p.components.is_empty() {
            *p = crate::demos::layout::arrange(p.clone());
        }

        let issues = crate::subassembly::validate(p);
        let validation_errors = issues.iter().filter(|i| i.error).count();

        Ok(json!({
            "assembly": asm.name,
            "bodies_created": bodies_created.len(),
            "joints_created": joints_created.len(),
            "motors_created": motors_created.len(),
            "connections_created": connections_created,
            "grubler_dof": mig.grubler_dof,
            "over_constrained": mig.over_constrained,
            "validation_errors": validation_errors,
            "bodies": bodies_created,
            "joints": joints_created,
            "motors": motors_created,
            "warnings": mig.warnings,
        }))
    }

    pub(super) fn cad_convert_to_model(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let asm = p.assemblies[asm_idx].clone();
        let default_density = f_arg(a, "default_density")?.unwrap_or(7850.0);
        let clear_existing = b_arg(a, "clear_existing")?.unwrap_or(false);
        let arrange = b_arg(a, "arrange")?.unwrap_or(true);
        let out = convert_assembly_to_project_inner(&asm, p, default_density, clear_existing, arrange)?;
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_measure_interference(p: &Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let asm = &p.assemblies[asm_idx];
        let only_hit = b_arg(a, "only_intersecting")?.unwrap_or(false);

        let mut solids: BTreeMap<String, EvaluatedSolid> = BTreeMap::new();
        for part in &asm.parts {
            let s = evaluate_part(part, &BTreeMap::new())?;
            solids.insert(part.id.clone(), s);
        }
        let pairs = measure_interference(asm, &solids);
        let intersecting_count = pairs.iter().filter(|pr| pr.intersects).count();
        let min_clearance = pairs
            .iter()
            .map(|pr| pr.min_clearance)
            .fold(f64::INFINITY, f64::min);
        let shown: Vec<_> = pairs
            .into_iter()
            .filter(|pr| !only_hit || pr.intersects)
            .collect();

        let out = json!({
            "assembly": asm.name,
            "total_pairs": shown.len(),
            "intersecting_count": intersecting_count,
            "min_clearance_m": if min_clearance.is_finite() { json!(min_clearance) } else { Json::Null },
            "pairs": shown,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }

    pub(super) fn cad_prep(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
        let asm_name = p.assemblies[asm_idx].name.clone();
        let part_id = p.assemblies[asm_idx].parts[part_idx].id.clone();
        let solid = evaluate_part(&p.assemblies[asm_idx].parts[part_idx], &BTreeMap::new())?;
        let op_s = s_arg(a, "op").ok_or("missing 'op'")?;
        let apply = b_arg(a, "apply")?.unwrap_or(false);

        match norm(op_s).as_str() {
            "healmesh" | "heal" => {
                let weld_tol = f_arg(a, "weld_tol")?.unwrap_or(1e-6);
                let (healed, report) = heal_mesh(&solid, weld_tol);
                let (nv, nt) = (healed.verts.len(), healed.tris.len());
                if apply {
                    let part = &mut p.assemblies[asm_idx].parts[part_idx];
                    part.features.clear();
                    part.add_feature(
                        "healed_mesh",
                        CadFeatureKind::ImportedMesh {
                            verts: healed.verts,
                            tris: healed.tris,
                            tag: "healed_surface".into(),
                        },
                    );
                }
                let out = json!({
                    "assembly": asm_name,
                    "part_id": part_id,
                    "op": "heal_mesh",
                    "applied": apply,
                    "result_verts": nv,
                    "result_tris": nt,
                    "report": report,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "defeaturesolid" | "defeature" => {
                let min_face_area = f_arg(a, "min_face_area")?.unwrap_or(1e-6);
                let max_fillet_radius = f_arg(a, "max_fillet_radius")?.unwrap_or(0.002);
                let sliver_aspect = f_arg(a, "sliver_aspect")?.unwrap_or(20.0);
                let (defeat, report) = defeature_solid(&solid, min_face_area, max_fillet_radius, sliver_aspect);
                let (nv, nt) = (defeat.verts.len(), defeat.tris.len());
                if apply {
                    let part = &mut p.assemblies[asm_idx].parts[part_idx];
                    part.features.clear();
                    part.add_feature(
                        "defeatured_mesh",
                        CadFeatureKind::ImportedMesh {
                            verts: defeat.verts,
                            tris: defeat.tris,
                            tag: "defeatured_surface".into(),
                        },
                    );
                }
                let out = json!({
                    "assembly": asm_name,
                    "part_id": part_id,
                    "op": "defeature_solid",
                    "applied": apply,
                    "result_verts": nv,
                    "result_tris": nt,
                    "report": report,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "extractmidsurface" | "midsurface" => {
                let max_thickness = f_arg(a, "max_thickness")?.unwrap_or(0.02);
                let mid = extract_midsurface(&solid, max_thickness)?;
                let out = json!({
                    "assembly": asm_name,
                    "part_id": part_id,
                    "op": "extract_midsurface",
                    "verts": mid.verts.len(),
                    "tris": mid.tris.len(),
                    "pair_count": mid.pair_count,
                    "mean_thickness_m": mid.mean_thickness,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "extractbeamcenterline" | "beamcenterline" | "beam" => {
                let beam = extract_beam_centerline(&solid)?;
                let out = json!({
                    "assembly": asm_name,
                    "part_id": part_id,
                    "op": "extract_beam_centerline",
                    "beam": beam,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "extractfluidvolume" | "fluidvolume" | "fluid" => {
                let mode_s = s_arg(a, "fluid_mode").unwrap_or("enclosure");
                let mode = match norm(mode_s).as_str() {
                    "enclosure" | "external" => FluidVolumeMode::Enclosure {
                        pad_neg: arg(a, "pad_neg").and_then(params::vec3_of).unwrap_or([0.2, 0.2, 0.2]),
                        pad_pos: arg(a, "pad_pos").and_then(params::vec3_of).unwrap_or([0.5, 0.2, 0.2]),
                    },
                    "internalcavity" | "cavity" | "internal" => {
                        let empty = Map::new();
                        let obj_map = a.as_object().unwrap_or(&empty);
                        FluidVolumeMode::InternalCavity {
                            cap_faces: parse_entity_id_list(obj_map, "cap_faces", omp_cad::CadEntityKind::Face)?,
                        }
                    }
                    _ => return Err(format!("unknown fluid_mode '{mode_s}'; use enclosure or internal_cavity")),
                };
                let fluid = extract_fluid_volume(&solid, mode)?;
                let mp = compute_mass_props(&fluid, 1.0);
                let face_tags: Vec<String> = fluid.faces.iter().map(|f| f.id.tag.clone()).collect();
                let (nv, nt, bbox) = (fluid.verts.len(), fluid.tris.len(), fluid.bbox);
                let mut created_part_id: Option<String> = None;
                if apply {
                    let fpid = format!("{part_id}_fluid");
                    let mut fpart = CadPart::new(&fpid, format!("{part_id} Fluid"));
                    fpart.add_feature(
                        "fluid_volume",
                        CadFeatureKind::ImportedMesh {
                            verts: fluid.verts,
                            tris: fluid.tris,
                            tag: "fluid_volume".into(),
                        },
                    );
                    let asm = &mut p.assemblies[asm_idx];
                    asm.parts.retain(|pt| pt.id != fpid);
                    asm.parts.push(fpart);
                    if !asm.instances.iter().any(|i| i.id == fpid) {
                        asm.instances.push(PartInstance {
                            id: fpid.clone(),
                            name: format!("{part_id} Fluid"),
                            part_id: fpid.clone(),
                            transform: Transform3D::identity(),
                            fixed: true,
                            material_override: None,
                            physics_role: PhysicsRole::CfdFluid,
                        });
                    }
                    created_part_id = Some(fpid);
                }
                let out = json!({
                    "assembly": asm_name,
                    "part_id": part_id,
                    "op": "extract_fluid_volume",
                    "applied": apply,
                    "created_part_id": created_part_id,
                    "verts": nv,
                    "tris": nt,
                    "fluid_volume_m3": mp.volume,
                    "surface_area_m2": mp.surface_area,
                    "faces": face_tags,
                    "bbox": {"min": bbox.0, "max": bbox.1},
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            other => Err(format!(
                "unknown cad_prep op '{other}'; valid: heal_mesh, defeature_solid, extract_midsurface, extract_beam_centerline, extract_fluid_volume"
            )),
        }
    }

    pub(super) fn cad_brep_command(p: &mut Project, a: &Json) -> Result<String, String> {
        let asm_name = s_arg(a, "assembly").ok_or("missing 'assembly'")?;
        let command = s_arg(a, "command").ok_or("missing 'command'")?;
        let params = a.get("params").cloned().unwrap_or_else(|| json!({}));

        let idx = if let Some(i) = p.assemblies.iter().position(|x| x.name == asm_name) {
            i
        } else {
            p.assemblies.push(AssemblyAsset::new(asm_name));
            p.assemblies.len() - 1
        };

        let (reply, bodies) = crate::geom::solidcraft_bridge::run_solidcraft_command_on_assembly(
            &mut p.assemblies[idx],
            command,
            params,
        )?;
        let bodies_json: Vec<Json> = bodies
            .iter()
            .map(|b| {
                json!({
                    "name": b.name,
                    "volume_m3": b.volume_m3,
                    "area_m2": b.area_m2,
                    "centroid_m": b.centroid_m,
                    "faces": b.faces_count,
                    "edges": b.edges_count,
                    "verts": b.verts_m.len(),
                    "tris": b.tris.len(),
                })
            })
            .collect();
        let out = json!({
            "assembly": asm_name,
            "command": command,
            "reply": reply,
            "bodies": bodies_json,
        });
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
    }
}

// =================================================================================================
// Unified Materials & First-Class 1D/2D/3D Lookup Tables
// =================================================================================================
mod mat_tools {
    use super::*;
    use crate::materials::{
        LAMBDA_D_NM, MaterialCategory, MaterialDef, MaterialState, PropLaw, T_REF_K, TableAsset,
        TableAxis, TableExtrap, TableInterp, apply_material_to_component_params,
        find_builtin_material, find_material, find_table,
    };

    fn parse_category(s: &str) -> Result<MaterialCategory, String> {
        match norm(s).as_str() {
            "structuralalloy" | "alloy" | "metal" | "steel" => Ok(MaterialCategory::StructuralAlloy),
            "polymer" | "elastomer" | "plastic" => Ok(MaterialCategory::Polymer),
            "pcbpackaging" | "pcb" | "packaging" => Ok(MaterialCategory::PcbPackaging),
            "opticalglass" | "optical" | "glass" => Ok(MaterialCategory::OpticalGlass),
            "coolantfluid" | "coolant" | "fluid" => Ok(MaterialCategory::CoolantFluid),
            "phasechange" | "pcm" => Ok(MaterialCategory::PhaseChange),
            "magnetic" | "magnet" => Ok(MaterialCategory::Magnetic),
            "semiconductor" | "semi" => Ok(MaterialCategory::Semiconductor),
            "composite" => Ok(MaterialCategory::Composite),
            "custom" => Ok(MaterialCategory::Custom),
            _ => Err(format!(
                "unknown category '{s}'; valid: StructuralAlloy, Polymer, PcbPackaging, OpticalGlass, CoolantFluid, PhaseChange, Magnetic, Semiconductor, Composite, Custom"
            )),
        }
    }

    fn parse_prop_law(v: &Json) -> Result<PropLaw, String> {
        if let Some(n) = num_of(v) {
            return Ok(PropLaw::Const(n));
        }
        serde_json::from_value::<PropLaw>(v.clone())
            .map_err(|e| format!("invalid PropLaw (pass a number or PropLaw JSON): {e}"))
    }

    fn parse_state(a: &Json) -> Result<MaterialState, String> {
        let t = match (f_arg(a, "t_c")?, f_arg(a, "t_k")?) {
            (Some(tc), _) => tc + 273.15,
            (None, Some(tk)) => tk,
            (None, None) => T_REF_K,
        };
        Ok(MaterialState {
            t,
            freq: f_arg(a, "freq")?.unwrap_or(0.0),
            h_field: f_arg(a, "h_field")?.unwrap_or(0.0),
            strain: f_arg(a, "strain")?.unwrap_or(0.0),
            strain_rate: f_arg(a, "strain_rate")?.unwrap_or(0.0),
            wavelength_nm: f_arg(a, "wavelength_nm")?.unwrap_or(LAMBDA_D_NM),
            extra: std::collections::BTreeMap::new(),
        })
    }

    pub(super) fn manage_materials(p: &mut Project, a: &Json) -> Result<String, String> {
        let action = s_arg(a, "action").ok_or("missing 'action'")?;
        match norm(action).as_str() {
            "listbuiltins" | "builtins" => {
                let cat_filter = match s_arg(a, "category") {
                    Some(c) => Some(parse_category(c)?),
                    None => None,
                };
                let q = s_arg(a, "query").unwrap_or("").to_lowercase();
                let st_ref = MaterialState::default();
                // the global library: the built-in presets, then the materials of installed material packages
                let library = crate::materials::library_materials();
                let items: Vec<Json> = library
                    .entries
                    .iter()
                    .filter(|e| cat_filter.is_none_or(|c| e.material.category == c))
                    .filter(|e| {
                        let m = &e.material;
                        q.is_empty()
                            || m.id.to_lowercase().contains(&q)
                            || m.name.to_lowercase().contains(&q)
                            || m.description.to_lowercase().contains(&q)
                    })
                    .map(|e| {
                        let m = &e.material;
                        let r = m.resolve(&st_ref, &e.tables);
                        let mut item = json!({
                            "id": m.id,
                            "name": m.name,
                            "category": m.category.label(),
                            "rho": r.rho,
                            "E": r.youngs,
                            "nu": r.poisson,
                            "k_th": r.k_th,
                            "cp": r.cp,
                        });
                        if let Some(pkg) = &e.package {
                            item["package"] = json!(pkg);
                        }
                        item
                    })
                    .collect();
                let out = json!({"count": items.len(), "builtins": items});
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "list" => {
                let q = s_arg(a, "query").unwrap_or("").to_lowercase();
                let st_ref = MaterialState::default();
                let items: Vec<Json> = p
                    .materials
                    .iter()
                    .filter(|m| q.is_empty() || m.id.to_lowercase().contains(&q) || m.name.to_lowercase().contains(&q))
                    .map(|m| {
                        let r = m.resolve(&st_ref, &p.tables);
                        json!({
                            "id": m.id,
                            "name": m.name,
                            "category": m.category.label(),
                            "rho": r.rho,
                            "E": r.youngs,
                            "nu": r.poisson,
                            "k_th": r.k_th,
                            "cp": r.cp,
                        })
                    })
                    .collect();
                let out = json!({"count": items.len(), "materials": items});
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "addbuiltin" => {
                let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("add_builtin requires 'id'")?;
                let mat = find_builtin_material(id_q)
                    .ok_or_else(|| format!("unknown built-in material '{id_q}'; call manage_materials action='list_builtins'"))?;
                let (mid, mname) = (mat.id.clone(), mat.name.clone());
                // a material of an installed package brings the tables it refers to
                crate::materials::import_library_tables(&mat, &mut p.tables);
                if let Some(ex) = p.materials.iter_mut().find(|m| m.id.eq_ignore_ascii_case(&mid)) {
                    *ex = mat;
                } else {
                    p.materials.push(mat);
                }
                Ok(format!("added built-in material '{mid}' ({mname}); project has {} material(s)", p.materials.len()))
            }
            "addcustom" => {
                let mat = if let Some(raw) = arg(a, "material") {
                    serde_json::from_value::<MaterialDef>(raw.clone())
                        .map_err(|e| format!("invalid MaterialDef JSON: {e}"))?
                } else {
                    let id = s_arg(a, "id").ok_or("add_custom requires 'id' (or 'material' object)")?.trim().to_string();
                    if id.is_empty() {
                        return Err("'id' must not be empty".into());
                    }
                    let name = s_arg(a, "name").unwrap_or(&id).trim().to_string();
                    let category = match s_arg(a, "category") {
                        Some(c) => parse_category(c)?,
                        None => MaterialCategory::Custom,
                    };
                    let description = s_arg(a, "description").unwrap_or("").to_string();
                    let empty = Map::new();
                    let pr = arg(a, "props").and_then(|v| v.as_object()).unwrap_or(&empty);
                    let law_or = |keys: &[&str], def: f64| -> Result<PropLaw, String> {
                        for k in keys {
                            if let Some(v) = pr.get(*k).filter(|x| !x.is_null()) {
                                return parse_prop_law(v);
                            }
                        }
                        Ok(PropLaw::Const(def))
                    };
                    let opt_law = |keys: &[&str]| -> Result<Option<PropLaw>, String> {
                        for k in keys {
                            if let Some(v) = pr.get(*k).filter(|x| !x.is_null()) {
                                return Ok(Some(parse_prop_law(v)?));
                            }
                        }
                        Ok(None)
                    };
                    let sellmeier = match pr.get("sellmeier").and_then(|v| v.as_array()) {
                        Some(arr) if arr.len() == 6 => {
                            let mut s = [0.0; 6];
                            for i in 0..6 {
                                s[i] = num_of(&arr[i]).ok_or("sellmeier must be 6 numbers")?;
                            }
                            Some(s)
                        }
                        None => None,
                        _ => return Err("sellmeier must be [B1, B2, B3, C1, C2, C3]".into()),
                    };
                    let steinmetz = match pr.get("steinmetz").and_then(|v| v.as_array()) {
                        Some(arr) if arr.len() == 3 => Some([
                            num_of(&arr[0]).ok_or("steinmetz[0] must be number")?,
                            num_of(&arr[1]).ok_or("steinmetz[1] must be number")?,
                            num_of(&arr[2]).ok_or("steinmetz[2] must be number")?,
                        ]),
                        None => None,
                        _ => return Err("steinmetz must be [ks, alpha, beta]".into()),
                    };
                    MaterialDef {
                        id,
                        name,
                        category,
                        description,
                        color: [160, 168, 178, 255],
                        appearance: None,
                        rho: law_or(&["rho", "density"], 7850.0)?,
                        youngs: law_or(&["youngs", "E", "e"], 200e9)?,
                        poisson: law_or(&["poisson", "nu"], 0.30)?,
                        yield_stress: opt_law(&["yield_stress", "yield", "sigma_y"])?,
                        hardening_modulus: opt_law(&["hardening_modulus", "hardening"])?,
                        orthotropic: None,
                        constitutive: None,
                        k_th: law_or(&["k_th", "k", "thermal_conductivity"], 45.0)?,
                        k_th_ortho: None,
                        cp: law_or(&["cp", "specific_heat"], 460.0)?,
                        alpha_cte: law_or(&["alpha_cte", "alpha", "cte"], 1.2e-5)?,
                        emissivity: law_or(&["emissivity"], 0.7)?,
                        pcm: None,
                        sigma_el: law_or(&["sigma_el", "sigma"], 0.0)?,
                        eps_r: law_or(&["eps_r", "dk"], 1.0)?,
                        tan_delta: law_or(&["tan_delta", "df"], 0.0)?,
                        mu_r: law_or(&["mu_r"], 1.0)?,
                        bh_table: pr.get("bh_table").and_then(|v| v.as_str()).map(str::to_string),
                        bh_inline: None,
                        curie_temp: pr.get("curie_temp").and_then(num_of),
                        br_remanence: opt_law(&["br_remanence", "br"])?,
                        steinmetz,
                        n_refractive: opt_law(&["n_refractive", "n"])?,
                        sellmeier,
                        dn_dt: pr.get("dn_dt").and_then(num_of),
                    }
                };
                let (mid, mname) = (mat.id.clone(), mat.name.clone());
                if let Some(ex) = p.materials.iter_mut().find(|m| m.id.eq_ignore_ascii_case(&mid)) {
                    *ex = mat;
                } else {
                    p.materials.push(mat);
                }
                Ok(format!("stored custom material '{mid}' ({mname}); project has {} material(s)", p.materials.len()))
            }
            "eval" => {
                let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("eval requires 'id'")?;
                let mat = find_material(&p.materials, id_q)
                    .ok_or_else(|| format!("unknown material '{id_q}'"))?;
                let state = parse_state(a)?;
                if let Some(prop) = s_arg(a, "prop") {
                    let val = mat.eval_prop(prop, &state, &p.tables)?;
                    let out = json!({
                        "material": mat.id,
                        "prop": prop,
                        "value": val,
                        "unit": MaterialDef::prop_unit(prop),
                        "temperature_k": state.t,
                    });
                    return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
                }
                let r = mat.resolve(&state, &p.tables);
                let out = json!({
                    "id": mat.id,
                    "name": mat.name,
                    "temperature_k": state.t,
                    "freq_hz": state.freq,
                    "rho": r.rho,
                    "youngs": r.youngs,
                    "poisson": r.poisson,
                    "shear_modulus": r.shear_modulus,
                    "bulk_modulus": r.bulk_modulus,
                    "yield_stress": r.yield_stress,
                    "k_th": r.k_th,
                    "cp": r.cp,
                    "alpha_cte": r.alpha_cte,
                    "emissivity": r.emissivity,
                    "sigma_el": r.sigma_el,
                    "eps_r": r.eps_r,
                    "tan_delta": r.tan_delta,
                    "mu_r": r.mu_r,
                    "br_remanence": r.br_remanence,
                    "n_refractive": r.n_refractive,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "assigntocomponent" | "assign" => {
                let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("assign_to_component requires 'id'")?;
                let mat = find_material(&p.materials, id_q)
                    .ok_or_else(|| format!("unknown material '{id_q}'"))?;
                if !p.materials.iter().any(|m| m.id.eq_ignore_ascii_case(&mat.id)) {
                    p.materials.push(mat.clone());
                }
                let cid = find_arg(p, a, "component")?;
                let state = parse_state(a)?;
                let tables_snap = p.tables.clone();
                let comp = p.comp_mut(cid).ok_or("no such component")?;
                let kind = comp.kind.clone();
                let cname = comp.name.clone();
                apply_material_to_component_params(&mat, &state, &tables_snap, &kind, &mut comp.params);
                Ok(format!(
                    "applied material '{}' ({}) at T = {} K to component #{} '{}' [{}]",
                    mat.id,
                    mat.name,
                    fmt_num(state.t),
                    cid,
                    cname,
                    kind
                ))
            }
            other => Err(format!(
                "unknown manage_materials action '{other}'; valid: list_builtins, list, add_builtin, add_custom, eval, assign_to_component"
            )),
        }
    }

    fn parse_interp(s: Option<&str>) -> Result<TableInterp, String> {
        match s.map(norm).as_deref() {
            None | Some("linear") => Ok(TableInterp::Linear),
            Some("akima") => Ok(TableInterp::Akima),
            Some("monotoniccubic" | "pchip" | "cubic" | "monotonic") => Ok(TableInterp::MonotonicCubic),
            Some(other) => Err(format!("unknown interp '{other}'; use linear, akima, or monotonic_cubic")),
        }
    }

    fn parse_extrap(s: Option<&str>) -> Result<TableExtrap, String> {
        match s.map(norm).as_deref() {
            None | Some("clamp") => Ok(TableExtrap::Clamp),
            Some("linear") => Ok(TableExtrap::Linear),
            Some("error") => Ok(TableExtrap::Error),
            Some(other) => Err(format!("unknown extrap '{other}'; use clamp, linear, or error")),
        }
    }

    fn parse_f64_vec(v: &Json, label: &str) -> Result<Vec<f64>, String> {
        let arr = v.as_array().ok_or_else(|| format!("'{label}' must be an array of numbers"))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(sub) = item.as_array() {
                for x in sub {
                    out.push(num_of(x).ok_or_else(|| format!("'{label}' entries must be finite numbers"))?);
                }
            } else {
                out.push(num_of(item).ok_or_else(|| format!("'{label}' entries must be finite numbers"))?);
            }
        }
        Ok(out)
    }

    fn parse_axis(v: &Json, label: &str) -> Result<TableAxis, String> {
        let o = v.as_object().ok_or_else(|| format!("'{label}' must be {{name, unit?, coords}}"))?;
        let name = o.get("name").and_then(|x| x.as_str()).unwrap_or(label).to_string();
        let unit = o.get("unit").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let coords = parse_f64_vec(
            o.get("coords").ok_or_else(|| format!("'{label}' missing 'coords'"))?,
            &format!("{label}.coords"),
        )?;
        Ok(TableAxis { name, unit, coords })
    }

    fn upsert_table(p: &mut Project, tbl: TableAsset) {
        if let Some(ex) = p.tables.iter_mut().find(|t| t.name.eq_ignore_ascii_case(&tbl.name)) {
            *ex = tbl;
        } else {
            p.tables.push(tbl);
        }
    }

    pub(super) fn manage_tables(c: &mut Ctx, a: &Json) -> Result<String, String> {
        let action = s_arg(a, "action").ok_or("missing 'action'")?;
        match norm(action).as_str() {
            "list" => {
                let items: Vec<Json> = c
                    .project
                    .tables
                    .iter()
                    .map(|t| {
                        json!({
                            "name": t.name,
                            "ndim": t.ndim(),
                            "axes": t.axes.iter().map(|ax| json!({"name": ax.name, "unit": ax.unit, "len": ax.coords.len()})).collect::<Vec<_>>(),
                            "value_unit": t.value_unit,
                            "interp": t.interp.label(),
                            "extrap": t.extrap.label(),
                        })
                    })
                    .collect();
                let out = json!({"count": items.len(), "tables": items});
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "add1d" => {
                let name = s_arg(a, "name").ok_or("add_1d requires 'name'")?.trim().to_string();
                let axis_name = s_arg(a, "axis_name").unwrap_or("x").to_string();
                let axis_unit = s_arg(a, "axis_unit").unwrap_or("").to_string();
                let xs = parse_f64_vec(arg(a, "coords").ok_or("add_1d requires 'coords'")?, "coords")?;
                let vals = parse_f64_vec(arg(a, "values").ok_or("add_1d requires 'values'")?, "values")?;
                let mut tbl = TableAsset::new_1d(
                    name.clone(),
                    axis_name,
                    axis_unit,
                    xs,
                    vals,
                    s_arg(a, "value_unit").unwrap_or(""),
                    parse_interp(s_arg(a, "interp"))?,
                    parse_extrap(s_arg(a, "extrap"))?,
                )?;
                if let Some(desc) = s_arg(a, "description") {
                    tbl.description = desc.to_string();
                }
                let n = tbl.values.len();
                upsert_table(c.project, tbl);
                Ok(format!("stored 1D table '{name}' ({n} points)"))
            }
            "add2d" => {
                let name = s_arg(a, "name").ok_or("add_2d requires 'name'")?.trim().to_string();
                let ax0 = parse_axis(arg(a, "axis0").ok_or("add_2d requires 'axis0'")?, "axis0")?;
                let ax1 = parse_axis(arg(a, "axis1").ok_or("add_2d requires 'axis1'")?, "axis1")?;
                let vals = parse_f64_vec(arg(a, "values").ok_or("add_2d requires 'values'")?, "values")?;
                let (nx, ny) = (ax0.coords.len(), ax1.coords.len());
                let mut tbl = TableAsset::new_2d(
                    name.clone(),
                    ax0,
                    ax1,
                    vals,
                    s_arg(a, "value_unit").unwrap_or(""),
                    parse_interp(s_arg(a, "interp"))?,
                    parse_extrap(s_arg(a, "extrap"))?,
                )?;
                if let Some(desc) = s_arg(a, "description") {
                    tbl.description = desc.to_string();
                }
                upsert_table(c.project, tbl);
                Ok(format!("stored 2D table '{name}' ({nx} x {ny} grid)"))
            }
            "importcsv" => {
                let name = s_arg(a, "name").ok_or("import_csv requires 'name'")?.trim().to_string();
                let text = if let Some(inline) = s_arg(a, "csv") {
                    inline.to_string()
                } else if let Some(path) = s_arg(a, "path") {
                    std::fs::read_to_string(path)
                        .map_err(|e| format!("cannot read CSV '{path}': {e}"))?
                } else {
                    return Err("import_csv requires 'csv' text or 'path'".into());
                };
                let interp = parse_interp(s_arg(a, "interp"))?;
                let mode = norm(s_arg(a, "csv_mode").unwrap_or("1d"));
                let mut tbl = match mode.as_str() {
                    "1d" => TableAsset::from_csv_1d(
                        name.clone(),
                        &text,
                        u_arg(a, "x_col")?.unwrap_or(0),
                        u_arg(a, "y_col")?.unwrap_or(1),
                        interp,
                    )?,
                    "2dgrid" | "2d" => TableAsset::from_csv_2d_grid(
                        name.clone(),
                        &text,
                        s_arg(a, "axis0_name").unwrap_or("x"),
                        s_arg(a, "axis0_unit").unwrap_or(""),
                        s_arg(a, "axis1_name").unwrap_or("y"),
                        s_arg(a, "axis1_unit").unwrap_or(""),
                        s_arg(a, "value_unit").unwrap_or(""),
                        interp,
                    )?,
                    "scattered" | "3d" => {
                        let acols: Vec<usize> = arg(a, "axis_cols")
                            .and_then(|v| v.as_array())
                            .ok_or("csv_mode='scattered' requires 'axis_cols'")?
                            .iter()
                            .filter_map(num_of)
                            .map(|x| x as usize)
                            .collect();
                        let vcol = u_arg(a, "val_col")?.ok_or("csv_mode='scattered' requires 'val_col'")?;
                        TableAsset::from_csv_scattered(
                            name.clone(),
                            &text,
                            &acols,
                            vcol,
                            s_arg(a, "value_unit").unwrap_or(""),
                            interp,
                        )?
                    }
                    other => return Err(format!("unknown csv_mode '{other}'; use 1d, 2d_grid, or scattered")),
                };
                tbl.extrap = parse_extrap(s_arg(a, "extrap"))?;
                let ndim = tbl.ndim();
                let nvals = tbl.values.len();
                upsert_table(c.project, tbl);
                Ok(format!("imported {ndim}D table '{name}' ({nvals} values)"))
            }
            "eval" => {
                let name = s_arg(a, "name").ok_or("eval requires 'name'")?;
                let tbl = find_table(&c.project.tables, name)
                    .ok_or_else(|| format!("table '{name}' not found"))?;
                let coords = parse_f64_vec(arg(a, "coords").ok_or("eval requires 'coords'")?, "coords")?;
                let val = tbl.eval(&coords)?;
                let grad = tbl.grad(&coords)?;
                let out = json!({
                    "name": tbl.name,
                    "coords": coords,
                    "value": val,
                    "grad": grad,
                    "value_unit": tbl.value_unit,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "fromdoe" => {
                let name = s_arg(a, "name").ok_or("from_doe requires 'name'")?.trim().to_string();
                let interp = parse_interp(s_arg(a, "interp"))?;
                let axis_names_owned: Vec<String> = arg(a, "axis_params")
                    .and_then(|v| v.as_array())
                    .ok_or("from_doe requires 'axis_params' (1..=3 parameter names)")?
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect();
                let axis_refs: Vec<&str> = axis_names_owned.iter().map(String::as_str).collect();
                let value_unit = s_arg(a, "value_unit").unwrap_or("");

                let mut tbl = if let Some(s_arr) = arg(a, "samples").and_then(|v| v.as_array()) {
                    let units_owned: Vec<String> = arg(a, "axis_units")
                        .and_then(|v| v.as_array())
                        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                        .unwrap_or_else(|| vec![String::new(); axis_refs.len()]);
                    let unit_refs: Vec<&str> = units_owned.iter().map(String::as_str).collect();
                    let mut samples = Vec::with_capacity(s_arr.len());
                    for item in s_arr {
                        let o = item.as_object().ok_or("each sample must be {coords, value}")?;
                        let cs = parse_f64_vec(o.get("coords").ok_or("sample missing 'coords'")?, "coords")?;
                        let val = o.get("value").and_then(num_of).ok_or("sample missing number 'value'")?;
                        samples.push((cs, val));
                    }
                    TableAsset::from_doe_cases(name.clone(), &axis_refs, &unit_refs, value_unit, &samples, interp)?
                } else {
                    if c.results.is_empty() {
                        return Err("no simulation results available for from_doe; run_study first or pass explicit 'samples'".into());
                    }
                    let q = s_arg(a, "channel")
                        .ok_or("from_doe requires 'channel' selector (or explicit 'samples')")?
                        .trim()
                        .to_lowercase();
                    TableAsset::from_case_results(
                        name.clone(),
                        &c.project.cases,
                        c.results,
                        &axis_refs,
                        value_unit,
                        |res| {
                            if let Some((_, _, v, _)) = res.metrics.iter().find(|(comp, nm, _, _)| {
                                format!("{comp} | {nm}").to_lowercase().contains(&q)
                                    || nm.to_lowercase().contains(&q)
                            }) {
                                return Some(*v);
                            }
                            for (ci, ch) in res.channels.iter().enumerate() {
                                let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
                                if full.contains(&q) || ch.name.to_lowercase().contains(&q) {
                                    if let Some(v) = res.data.get(ci).and_then(|d| d.last()).copied() {
                                        return Some(v);
                                    }
                                }
                            }
                            None
                        },
                        interp,
                    )?
                };
                tbl.extrap = parse_extrap(s_arg(a, "extrap"))?;
                let dims: Vec<usize> = tbl.axes.iter().map(|ax| ax.coords.len()).collect();
                upsert_table(c.project, tbl);
                Ok(format!("created {}D DOE table '{name}' with grid {:?}", dims.len(), dims))
            }
            other => Err(format!(
                "unknown manage_tables action '{other}'; valid: list, add_1d, add_2d, import_csv, eval, from_doe"
            )),
        }
    }
}

// =================================================================================================
// Structural Post-Processing & Psychoacoustics
// =================================================================================================
mod post_tools {
    use super::*;
    use crate::comp::{
        FailureCriterion, PlyMaterial, compute_abd, first_ply_failure, parse_stackup_notation,
        solve_clt,
    };
    use crate::post::{
        CombinationRule, comac, combine_load_cases, eval_mesh_field_expr, extract_mode_vectors,
        frac, linearize_stress_path, mac_matrix,
    };
    use crate::psychoacoustics::{
        AirProperties, FieldType, HrtfModel, ListenerPose, Weighting, WindowKind, analyze_tonality,
        compute_epnl, compute_frf, equivalent_level, fluctuation_strength, loudness_time_varying,
        order_tracking, render_binaural_moving_source, roughness, sharpness_from_specific,
        write_stereo_wav, zwicker_loudness,
    };
    use num_complex::Complex64;
    use std::collections::BTreeMap;

    fn extract_mesh_fields_from_case(r: &CaseResult, frame_opt: Option<usize>) -> Result<BTreeMap<String, Vec<f64>>, String> {
        let frames = if !r.frames.is_empty() {
            &r.frames
        } else if let Some(m) = r.modes.first() {
            &m.frames
        } else {
            return Err("case result contains no mesh frames; pass explicit 'fields'".into());
        };
        let fi = frame_opt.unwrap_or(frames.len() - 1).min(frames.len() - 1);
        let snap = &frames[fi];
        let ref_snap = &frames[0];
        let n = snap.nodes.len();
        let mut fields = BTreeMap::new();
        if n > 0 {
            let mut xs = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            let mut zs = Vec::with_capacity(n);
            let mut ux = Vec::with_capacity(n);
            let mut uy = Vec::with_capacity(n);
            let mut uz = Vec::with_capacity(n);
            let mut umag = Vec::with_capacity(n);
            for i in 0..n {
                let p = snap.nodes[i];
                let p0 = ref_snap.nodes.get(i).copied().unwrap_or(p);
                let dx = p[0] as f64 - p0[0] as f64;
                let dy = p[1] as f64 - p0[1] as f64;
                let dz = p[2] as f64 - p0[2] as f64;
                xs.push(p[0] as f64);
                ys.push(p[1] as f64);
                zs.push(p[2] as f64);
                ux.push(dx);
                uy.push(dy);
                uz.push(dz);
                umag.push((dx * dx + dy * dy + dz * dz).sqrt());
            }
            fields.insert("x".into(), xs);
            fields.insert("y".into(), ys);
            fields.insert("z".into(), zs);
            fields.insert("ux".into(), ux);
            fields.insert("uy".into(), uy);
            fields.insert("uz".into(), uz);
            fields.insert("umag".into(), umag);
            if snap.field.len() == n {
                fields.insert("field".into(), snap.field.iter().map(|&v| v as f64).collect());
            }
        } else if let Some(st0) = snap.stress.first()
            && !st0.is_empty()
        {
            fields.insert("vm_stress".into(), st0.iter().map(|&v| v as f64).collect());
        } else {
            return Err("snapshot contains neither FE nodes nor elemental stresses".into());
        }
        Ok(fields)
    }

    pub(super) fn post_structural(c: &Ctx, a: &Json) -> Result<String, String> {
        let action = s_arg(a, "action").ok_or("missing 'action'")?;
        match norm(action).as_str() {
            "linearizestress" | "linearize" | "scl" => {
                let p_start = arg(a, "p_start")
                    .and_then(params::vec3_of)
                    .ok_or("linearize_stress requires 'p_start' [x, y, z]")?;
                let p_end = arg(a, "p_end")
                    .and_then(params::vec3_of)
                    .ok_or("linearize_stress requires 'p_end' [x, y, z]")?;
                let n_samples = u_arg(a, "n_samples")?.unwrap_or(51);
                let dx = p_end[0] - p_start[0];
                let dy = p_end[1] - p_start[1];
                let dz = p_end[2] - p_start[2];
                let thick = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-18);

                let res = if let Some(s_arr) = arg(a, "stress_samples").and_then(|v| v.as_array()) {
                    let mut table: Vec<[f64; 6]> = Vec::with_capacity(s_arr.len());
                    for row in s_arr {
                        let ra = row.as_array().ok_or("each stress_samples row must be 6 numbers [sxx, syy, szz, txy, tyz, txz]")?;
                        if ra.len() != 6 {
                            return Err("each stress_samples row must have 6 Voigt components".into());
                        }
                        let mut v = [0.0; 6];
                        for k in 0..6 {
                            v[k] = num_of(&ra[k]).ok_or("stress component must be a finite number")?;
                        }
                        table.push(v);
                    }
                    if table.len() < 2 {
                        return Err("stress_samples needs at least 2 sample points along the SCL".into());
                    }
                    let n_use = if u_arg(a, "n_samples")?.is_some() { n_samples } else { table.len() };
                    linearize_stress_path(p_start, p_end, n_use, |pt| {
                        let proj = ((pt[0] - p_start[0]) * dx + (pt[1] - p_start[1]) * dy + (pt[2] - p_start[2]) * dz)
                            / (thick * thick);
                        let u = proj.clamp(0.0, 1.0) * (table.len() - 1) as f64;
                        let i0 = (u.floor() as usize).min(table.len() - 1);
                        let i1 = (i0 + 1).min(table.len() - 1);
                        let f = u - i0 as f64;
                        let mut out = [0.0; 6];
                        for k in 0..6 {
                            out[k] = table[i0][k] * (1.0 - f) + table[i1][k] * f;
                        }
                        out
                    })?
                } else if let Some(eo) = arg(a, "stress_exprs").and_then(|v| v.as_object()) {
                    let keys = ["sxx", "syy", "szz", "txy", "tyz", "txz"];
                    let exprs: Vec<Option<String>> = keys
                        .iter()
                        .map(|k| eo.get(*k).and_then(|v| v.as_str()).map(str::to_string))
                        .collect();
                    let mut eval_err: Option<String> = None;
                    let r = linearize_stress_path(p_start, p_end, n_samples, |pt| {
                        let s = ((pt[0] - p_start[0]) * dx + (pt[1] - p_start[1]) * dy + (pt[2] - p_start[2]) * dz)
                            / thick;
                        let xi = (2.0 * s / thick - 1.0).clamp(-1.0, 1.0);
                        let lk = |name: &str| -> Option<(f64, String)> {
                            match name {
                                "x" => Some((pt[0], "m".into())),
                                "y" => Some((pt[1], "m".into())),
                                "z" => Some((pt[2], "m".into())),
                                "s" => Some((s, "m".into())),
                                "xi" => Some((xi, "-".into())),
                                "t" => Some((thick, "m".into())),
                                _ => None,
                            }
                        };
                        let mut out = [0.0; 6];
                        for (k, ex) in exprs.iter().enumerate() {
                            if let Some(txt) = ex {
                                match crate::expr::eval(txt, &lk, "") {
                                    Ok(v) => out[k] = v,
                                    Err(e) => {
                                        if eval_err.is_none() {
                                            eval_err = Some(format!("{} expression error: {e}", keys[k]));
                                        }
                                    }
                                }
                            }
                        }
                        out
                    })?;
                    if let Some(err) = eval_err {
                        return Err(err);
                    }
                    r
                } else {
                    return Err("linearize_stress requires 'stress_samples' or 'stress_exprs'".into());
                };

                let out = json!({
                    "thickness_m": res.thickness,
                    "p_start": res.p_start,
                    "p_end": res.p_end,
                    "n_samples": res.samples.len(),
                    "membrane": res.membrane,
                    "bending": res.bending,
                    "membrane_plus_bending_start": res.membrane_plus_bending_start,
                    "membrane_plus_bending_end": res.membrane_plus_bending_end,
                    "peak_start": res.peak_start,
                    "peak_end": res.peak_end,
                    "total_start": res.total_start,
                    "total_end": res.total_end,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "combinecases" | "combine" => {
                if c.results.is_empty() {
                    return Err("no simulation results available; run_study first".into());
                }
                let arr = arg(a, "cases")
                    .and_then(|v| v.as_array())
                    .ok_or("combine_cases requires 'cases': [{case, factor}, ...]")?;
                let mut weighted: Vec<(f64, &CaseResult)> = Vec::with_capacity(arr.len());
                for item in arr {
                    let o = item.as_object().ok_or("each cases item must be {case, factor}")?;
                    let ci = o.get("case").and_then(num_of).ok_or("cases item missing 'case'")? as usize;
                    let fac = o.get("factor").and_then(num_of).unwrap_or(1.0);
                    let r = c
                        .results
                        .iter()
                        .find(|r| r.case == ci)
                        .ok_or_else(|| format!("no result for case {ci}"))?;
                    weighted.push((fac, r));
                }
                let rule = match norm(s_arg(a, "rule").unwrap_or("linear")).as_str() {
                    "linear" => CombinationRule::Linear,
                    "srss" => CombinationRule::Srss,
                    "abs" => CombinationRule::Abs,
                    "min" => CombinationRule::Min,
                    "max" => CombinationRule::Max,
                    other => return Err(format!("unknown rule '{other}'; use linear, srss, abs, min, or max")),
                };
                let comb = combine_load_cases(&weighted, rule)?;
                let ch_summary: Vec<Json> = comb
                    .channels
                    .iter()
                    .enumerate()
                    .take(24)
                    .map(|(i, ch)| {
                        let d = &comb.data[i];
                        let mn = d.iter().copied().fold(f64::INFINITY, f64::min);
                        let mx = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let last = d.last().copied().unwrap_or(f64::NAN);
                        json!({"comp": ch.comp, "name": ch.name, "unit": ch.unit, "final": last, "min": mn, "max": mx})
                    })
                    .collect();
                let max_disp = comb
                    .nodal_displacements
                    .iter()
                    .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                    .fold(0.0f64, f64::max);
                let max_stress = comb
                    .stress_envelope
                    .iter()
                    .flat_map(|v| v.iter().copied())
                    .fold(0.0f64, f64::max);
                let out = json!({
                    "rule": comb.rule,
                    "factors": comb.factors,
                    "channel_count": comb.channels.len(),
                    "channels": ch_summary,
                    "metrics": comb.metrics,
                    "max_nodal_displacement_m": max_disp,
                    "max_stress_envelope_pa": max_stress,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "mac" | "modalcorrelation" | "frac" => {
                let mut out_map = Map::new();
                if let (Some(fa), Some(fb)) = (arg(a, "frf_a").and_then(|v| v.as_array()), arg(a, "frf_b").and_then(|v| v.as_array())) {
                    let parse_c = |arr: &[Json]| -> Result<Vec<Complex64>, String> {
                        arr.iter()
                            .map(|z| {
                                let pair = z.as_array().ok_or("FRF entry must be [re, im]")?;
                                if pair.len() < 2 {
                                    return Err("FRF entry must be [re, im]".into());
                                }
                                Ok(Complex64::new(
                                    num_of(&pair[0]).ok_or("FRF re must be number")?,
                                    num_of(&pair[1]).ok_or("FRF im must be number")?,
                                ))
                            })
                            .collect()
                    };
                    let ha = parse_c(fa)?;
                    let hb = parse_c(fb)?;
                    out_map.insert("frac".into(), json!(frac(&ha, &hb)));
                }

                let parse_modes = |v: &Json| -> Result<Vec<Vec<f64>>, String> {
                    let arr = v.as_array().ok_or("modes must be an array of numeric vectors")?;
                    arr.iter()
                        .map(|m| {
                            let mv = m.as_array().ok_or("each mode must be an array of numbers")?;
                            mv.iter()
                                .map(|x| num_of(x).ok_or_else(|| "mode entries must be finite numbers".into()))
                                .collect::<Result<Vec<f64>, String>>()
                        })
                        .collect()
                };

                let (modes_a, modes_b, freqs_a, freqs_b) = if let Some(ma_v) = arg(a, "modes_a") {
                    let ma = parse_modes(ma_v)?;
                    let mb = match arg(a, "modes_b") {
                        Some(mb_v) => parse_modes(mb_v)?,
                        None => ma.clone(),
                    };
                    (ma, mb, Vec::new(), Vec::new())
                } else if !c.results.is_empty() {
                    let ca = u_arg(a, "case_a")?.unwrap_or(0);
                    let cb = u_arg(a, "case_b")?.unwrap_or(ca);
                    let ra = c
                        .results
                        .iter()
                        .find(|r| r.case == ca)
                        .ok_or_else(|| format!("no results for case_a={ca}"))?;
                    let rb = c
                        .results
                        .iter()
                        .find(|r| r.case == cb)
                        .ok_or_else(|| format!("no results for case_b={cb}"))?;
                    (
                        extract_mode_vectors(&ra.modes),
                        extract_mode_vectors(&rb.modes),
                        ra.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
                        rb.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
                    )
                } else if !out_map.is_empty() {
                    return serde_json::to_string_pretty(&Json::Object(out_map)).map_err(|e| e.to_string());
                } else {
                    return Err("mac requires 'modes_a' or stored modal CaseResults".into());
                };

                let mac = mac_matrix(&modes_a, &modes_b);
                out_map.insert("n_modes_a".into(), json!(modes_a.len()));
                out_map.insert("n_modes_b".into(), json!(modes_b.len()));
                if !freqs_a.is_empty() {
                    out_map.insert("frequencies_a_hz".into(), json!(freqs_a));
                    out_map.insert("frequencies_b_hz".into(), json!(freqs_b));
                }
                out_map.insert("mac".into(), json!(mac));
                if let Some(pairs_v) = arg(a, "comac_pairs").and_then(|v| v.as_array()) {
                    let mut pairs = Vec::new();
                    for pr in pairs_v {
                        if let Some(pa) = pr.as_array()
                            && pa.len() >= 2
                            && let (Some(ia), Some(ib)) = (num_of(&pa[0]), num_of(&pa[1]))
                        {
                            pairs.push((ia as usize, ib as usize));
                        }
                    }
                    out_map.insert("comac".into(), json!(comac(&modes_a, &modes_b, &pairs)));
                }
                serde_json::to_string_pretty(&Json::Object(out_map)).map_err(|e| e.to_string())
            }
            "cltlaminate" | "clt" | "laminate" => {
                let stackup = s_arg(a, "stackup").ok_or("clt_laminate requires 'stackup' (e.g. '[0/45/-45/90]s')")?;
                let ply_t = f_arg(a, "ply_thickness")?.unwrap_or(0.125e-3);
                let mat = match arg(a, "material") {
                    None => PlyMaterial::carbon_epoxy_as4_3501_6(),
                    Some(Json::String(s)) => match norm(s).as_str() {
                        "carbonepoxy" | "carbon" | "as435016" | "cfrp" => PlyMaterial::carbon_epoxy_as4_3501_6(),
                        "eglass" | "eglassepoxy" | "glass" | "gfrp" => PlyMaterial::e_glass_epoxy(),
                        "nafemsr0031" | "nafems" => PlyMaterial::nafems_r0031(),
                        other => return Err(format!("unknown ply material preset '{other}'; use carbon_epoxy, e_glass, nafems_r0031, or a PlyMaterial object")),
                    },
                    Some(v) => serde_json::from_value::<PlyMaterial>(v.clone())
                        .map_err(|e| format!("invalid PlyMaterial object: {e}"))?,
                };
                let layup = parse_stackup_notation(stackup, ply_t, &mat)?;
                let abd = compute_abd(&layup)?;
                let n_force = arg(a, "n_force").and_then(params::vec3_of).unwrap_or([0.0; 3]);
                let m_moment = arg(a, "m_moment").and_then(params::vec3_of).unwrap_or([0.0; 3]);
                let resp = solve_clt(&abd, n_force, m_moment)?;
                let crit = match norm(s_arg(a, "criterion").unwrap_or("tsai_wu")).as_str() {
                    "tsaiwu" => FailureCriterion::TsaiWu,
                    "hashin" => FailureCriterion::Hashin,
                    "puck" => FailureCriterion::Puck,
                    "maxstress" => FailureCriterion::MaxStress,
                    "maxstrain" => FailureCriterion::MaxStrain,
                    other => return Err(format!("unknown failure criterion '{other}'; use tsai_wu, hashin, puck, max_stress, or max_strain")),
                };
                let fpf = first_ply_failure(&resp, &abd, crit)?;

                let out = json!({
                    "stackup": stackup,
                    "material": mat.name,
                    "ply_count": abd.plies.len(),
                    "total_thickness_m": abd.total_thickness,
                    "areal_mass_kg_m2": abd.areal_mass,
                    "effective_moduli": {
                        "Ex_pa": abd.ex,
                        "Ey_pa": abd.ey,
                        "Gxy_pa": abd.gxy,
                        "nuxy": abd.nuxy,
                        "Ex_flex_pa": abd.ex_flex,
                        "Ey_flex_pa": abd.ey_flex,
                        "Gxy_flex_pa": abd.gxy_flex,
                    },
                    "A": abd.a,
                    "B": abd.b,
                    "D": abd.d,
                    "midplane_strain": resp.midplane_strain,
                    "curvature": resp.curvature,
                    "first_ply_failure": {
                        "criterion": fpf.criterion,
                        "load_factor": fpf.load_factor,
                        "critical_ply": fpf.critical_ply,
                        "critical_z_m": fpf.critical_z,
                        "mode": fpf.mode,
                    },
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            "meshexpr" | "expr" => {
                let expr_txt = s_arg(a, "expression").ok_or("mesh_expr requires 'expression'")?;
                let fields: BTreeMap<String, Vec<f64>> = if let Some(fo) = arg(a, "fields").and_then(|v| v.as_object()) {
                    let mut map = BTreeMap::new();
                    for (k, v) in fo {
                        let arr = v.as_array().ok_or_else(|| format!("fields.{k} must be an array of numbers"))?;
                        let vec: Vec<f64> = arr
                            .iter()
                            .map(|x| num_of(x).ok_or_else(|| format!("fields.{k} contains non-number")))
                            .collect::<Result<_, _>>()?;
                        map.insert(k.clone(), vec);
                    }
                    map
                } else {
                    let ci = u_arg(a, "case")?.unwrap_or(0);
                    let r = crate::export::select_case(c.results, Some(ci))?;
                    extract_mesh_fields_from_case(r, u_arg(a, "frame")?)?
                };
                let res = eval_mesh_field_expr(expr_txt, &fields)?;
                let preview: Vec<f64> = res.values.iter().take(20).copied().collect();
                let out = json!({
                    "expression": res.expression,
                    "count": res.count,
                    "min": res.min,
                    "max": res.max,
                    "mean": res.mean,
                    "rms": res.rms,
                    "sample_values": preview,
                });
                serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
            }
            other => Err(format!(
                "unknown post_structural action '{other}'; valid: linearize_stress, combine_cases, mac, clt_laminate, mesh_expr"
            )),
        }
    }

    fn extract_acoustic_signal(
        r: &CaseResult,
        filter: Option<&str>,
    ) -> Result<(Vec<f64>, f64, String), String> {
        let q = filter.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());

        // 1. Prefer high-rate step-recorded acoustic tracks (`r.audio`).
        if let Some(tr) = r.audio.iter().find(|tr| {
            !tr.data.is_empty()
                && tr.dt > 0.0
                && match &q {
                    None => true,
                    Some(f) => {
                        let full = format!("{} | {}", tr.comp, tr.name).to_lowercase();
                        full.contains(f) || tr.comp.to_lowercase().contains(f) || tr.name.to_lowercase().contains(f)
                    }
                }
        }) {
            let samples: Vec<f64> = tr.data.iter().map(|&v| v as f64).collect();
            return Ok((samples, 1.0 / tr.dt, format!("{} | {} (audio track)", tr.comp, tr.name)));
        }

        // 2. Fallback to regular time-series channels (`r.channels` + `r.time`).
        if r.time.len() < 4 {
            return Err("case result has no audio tracks and fewer than 4 time samples".into());
        }
        let dt_avg = (r.time[r.time.len() - 1] - r.time[0]) / (r.time.len() - 1) as f64;
        if !(dt_avg > 0.0 && dt_avg.is_finite()) {
            return Err("non-positive time step in case result".into());
        }
        let fs = 1.0 / dt_avg;

        let pick_idx = if let Some(ref f) = q {
            r.channels.iter().enumerate().find_map(|(i, ch)| {
                let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
                (r.data.get(i).is_some_and(|d| d.len() >= 4)
                    && (full.contains(f) || ch.comp.to_lowercase().contains(f) || ch.name.to_lowercase().contains(f)))
                    .then_some(i)
            })
        } else {
            r.channels
                .iter()
                .enumerate()
                .find_map(|(i, ch)| {
                    let nl = ch.name.to_lowercase();
                    (r.data.get(i).is_some_and(|d| d.len() >= 4)
                        && (ch.unit == "Pa" || nl.contains("pressure") || nl.contains("sound") || nl.contains("mic")))
                        .then_some(i)
                })
                .or_else(|| r.channels.iter().enumerate().find_map(|(i, _)| r.data.get(i).is_some_and(|d| d.len() >= 4).then_some(i)))
        };

        let ci = pick_idx.ok_or_else(|| {
            let avail: Vec<String> = r.channels.iter().take(12).map(|ch| format!("{} | {} [{}]", ch.comp, ch.name, ch.unit)).collect();
            format!("no matching acoustic channel (available: {})", avail.join(", "))
        })?;
        let raw = &r.data[ci];
        let mean = raw.iter().sum::<f64>() / raw.len() as f64;
        let samples: Vec<f64> = raw.iter().map(|&v| v - mean).collect();
        let ch = &r.channels[ci];
        Ok((samples, fs, format!("{} | {} [{}]", ch.comp, ch.name, ch.unit)))
    }

    fn resample_channel_to_len(r: &CaseResult, filter: &str, target_len: usize, to_rpm: bool) -> Result<Vec<f64>, String> {
        let q = filter.trim().to_lowercase();
        let ci = r
            .channels
            .iter()
            .enumerate()
            .find_map(|(i, ch)| {
                let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
                (r.data.get(i).is_some_and(|d| d.len() >= 2)
                    && (full.contains(&q) || ch.comp.to_lowercase().contains(&q) || ch.name.to_lowercase().contains(&q)))
                    .then_some(i)
            })
            .ok_or_else(|| format!("channel '{filter}' not found in case result"))?;
        let src = &r.data[ci];
        let scale = if to_rpm && r.channels[ci].unit.contains("rad/s") {
            60.0 / std::f64::consts::TAU
        } else {
            1.0
        };
        let mut out = Vec::with_capacity(target_len);
        for k in 0..target_len {
            let u = (k as f64) * ((src.len() - 1) as f64) / ((target_len - 1).max(1) as f64);
            let i0 = (u.floor() as usize).min(src.len() - 1);
            let i1 = (i0 + 1).min(src.len() - 1);
            let frac = u - i0 as f64;
            out.push((src[i0] * (1.0 - frac) + src[i1] * frac) * scale);
        }
        Ok(out)
    }

    pub(super) fn analyze_psychoacoustics(c: &Ctx, a: &Json) -> Result<String, String> {
        let ci = u_arg(a, "case")?;
        let r = crate::export::select_case(c.results, ci)?;
        let (samples, fs, label) = extract_acoustic_signal(r, s_arg(a, "channel"))?;
        if samples.len() < 16 {
            return Err(format!("signal '{label}' is too short ({} samples)", samples.len()));
        }
        let field = match norm(s_arg(a, "field").unwrap_or("free")).as_str() {
            "free" => FieldType::Free,
            "diffuse" => FieldType::Diffuse,
            other => return Err(format!("unknown field '{other}'; use free or diffuse")),
        };

        let laeq = equivalent_level(&samples, fs, Weighting::A);
        let lceq = equivalent_level(&samples, fs, Weighting::C);
        let lzeq = equivalent_level(&samples, fs, Weighting::Z);
        let loud = zwicker_loudness(&samples, fs, field);
        let sharp = sharpness_from_specific(&loud.specific_loudness);
        let rough = roughness(&samples, fs);
        let fluc = fluctuation_strength(&samples, fs);
        let ton = analyze_tonality(&samples, fs);

        let mut out = Map::new();
        out.insert("case".into(), json!(r.case));
        out.insert("channel".into(), json!(label));
        out.insert("sample_rate_hz".into(), json!(fs));
        out.insert("samples".into(), json!(samples.len()));
        out.insert("duration_s".into(), json!(samples.len() as f64 / fs));
        out.insert("field".into(), json!(field));
        out.insert("laeq_dba".into(), json!(laeq));
        out.insert("lceq_dbc".into(), json!(lceq));
        out.insert("lzeq_db_spl".into(), json!(lzeq));
        out.insert("loudness_sone".into(), json!(loud.loudness_sone));
        out.insert("loudness_phon".into(), json!(loud.loudness_phon));
        out.insert("sharpness_acum".into(), json!(sharp));
        out.insert("roughness_asper".into(), json!(rough));
        out.insert("fluctuation_vacil".into(), json!(fluc));
        out.insert(
            "tonality".into(),
            json!({
                "tnr_db": ton.tnr_db,
                "pr_db": ton.pr_db,
                "prominent": ton.prominent,
                "tone_freq_hz": ton.tone_freq_hz,
                "din_kt_db": ton.din_kt_db,
                "aures_tu": ton.aures_tu,
                "detected_tones": ton.tones.iter().take(6).collect::<Vec<_>>(),
            }),
        );

        if b_arg(a, "time_varying")?.unwrap_or(false) {
            let tv = loudness_time_varying(&samples, fs, field);
            out.insert(
                "time_varying_loudness".into(),
                json!({
                    "frames": tv.time_s.len(),
                    "n5_sone": tv.n5,
                    "n50_sone": tv.n50,
                    "n_max_sone": tv.n_max,
                }),
            );
        }

        if b_arg(a, "epnl")?.unwrap_or(false) {
            let ep = compute_epnl(&samples, fs, 0.5);
            out.insert(
                "epnl".into(),
                json!({
                    "epnl_epndb": ep.epnl_epndb,
                    "pnltm_pndb": ep.pnltm,
                    "duration_corr_d_db": ep.duration_corr_d,
                }),
            );
        }

        if let Some(rpm_q) = s_arg(a, "rpm_channel") {
            let rpm_vec = resample_channel_to_len(r, rpm_q, samples.len(), true)?;
            let orders: Vec<f64> = arg(a, "orders")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(num_of).collect())
                .filter(|v: &Vec<f64>| !v.is_empty())
                .unwrap_or_else(|| vec![1.0, 2.0, 4.0, 6.0]);
            let ot = order_tracking(&samples, fs, &rpm_vec, &orders, 64, 4)?;
            let cuts: Vec<Json> = ot
                .order_cuts
                .iter()
                .map(|(ord, vals)| {
                    let peak = vals.iter().copied().fold(0.0f64, f64::max);
                    json!({"order": ord, "peak_pa": peak, "frames": vals.len()})
                })
                .collect();
            out.insert(
                "order_tracking".into(),
                json!({
                    "rpm_min": ot.rpm_axis.iter().copied().fold(f64::INFINITY, f64::min),
                    "rpm_max": ot.rpm_axis.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    "order_cuts": cuts,
                }),
            );
        }

        if let Some(in_q) = s_arg(a, "frf_input_channel") {
            let x_in = resample_channel_to_len(r, in_q, samples.len(), false)?;
            let nfft = (samples.len() / 2).clamp(16, 2048).next_power_of_two().min(samples.len());
            let overlap = nfft / 2;
            let frf = compute_frf(&x_in, &samples, fs, nfft, overlap, WindowKind::Hann)?;
            let (peak_k, peak_mag) = frf
                .h1
                .iter()
                .enumerate()
                .skip(1)
                .map(|(k, h)| (k, h.norm()))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((0, 0.0));
            out.insert(
                "frf".into(),
                json!({
                    "bins": frf.freq_hz.len(),
                    "peak_freq_hz": frf.freq_hz.get(peak_k).copied().unwrap_or(0.0),
                    "peak_h1_mag": peak_mag,
                    "peak_coherence": frf.coherence.get(peak_k).copied().unwrap_or(0.0),
                }),
            );
        }

        if let Some(wav_path) = s_arg(a, "wav_out") {
            let src_p0 = arg(a, "source_pos").and_then(params::vec3_of).unwrap_or([2.0, 0.0, 0.0]);
            let src_vel = arg(a, "source_vel").and_then(params::vec3_of).unwrap_or([0.0; 3]);
            let lis_pos = arg(a, "listener_pos").and_then(params::vec3_of).unwrap_or([0.0; 3]);
            let src_traj: Vec<[f64; 3]> = (0..samples.len())
                .map(|i| {
                    let t = i as f64 / fs;
                    [src_p0[0] + src_vel[0] * t, src_p0[1] + src_vel[1] * t, src_p0[2] + src_vel[2] * t]
                })
                .collect();
            let lis_poses = vec![ListenerPose { pos: lis_pos, ..ListenerPose::default() }; samples.len()];
            let (mut left, mut right) = render_binaural_moving_source(
                &samples,
                fs,
                &src_traj,
                &lis_poses,
                &HrtfModel::default(),
                Some(AirProperties::default()),
            )?;
            let peak = left
                .iter()
                .chain(&right)
                .map(|v| v.abs())
                .fold(0.0f64, f64::max)
                .max(1e-12);
            let gain = 0.9 / peak;
            for v in &mut left {
                *v *= gain;
            }
            for v in &mut right {
                *v *= gain;
            }
            let wav_bytes = write_stereo_wav(&left, &right, fs.round().clamp(1000.0, 192_000.0) as u32);
            std::fs::write(wav_path, &wav_bytes)
                .map_err(|e| format!("cannot write binaural WAV '{wav_path}': {e}"))?;
            out.insert("binaural_wav".into(), json!({"path": wav_path, "bytes": wav_bytes.len()}));
        }

        serde_json::to_string_pretty(&Json::Object(out)).map_err(|e| e.to_string())
    }
}

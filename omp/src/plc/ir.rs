//! Unified cyclic-scan IEC 61131-3 PLC intermediate representation (IR), typed value store,
//! deterministic scan execution (`input-image latch -> program eval -> output-image commit`),
//! timed fault-injection overrides, and per-scan diagnostic trace.
//!
//! # Cyclic Scan Execution Model (IEC 61131-3)
//!
//! Every PLC scan $k$ at simulation time $t_k$ with scan interval $\Delta t_k = t_k - t_{k-1}$ (`s`)
//! executes atomically in three deterministic phases:
//! 1. **Input-image latch (`DI`/`AI`)**: External plant measurements are sampled into `input_image`,
//!    scaled via $y_{\text{eng}} = s \cdot y_{\text{raw}} + b$ (or thresholded against `threshold`
//!    for `DI`), filtered through active [`FaultSpec`] windows $t_k \in [t_{\text{start}}, t_{\text{end}}]$,
//!    and copied to working variables before program evaluation begins.
//! 2. **Program evaluation (`ProgramIr`)**: All Structured Text (ST), Ladder Logic (LD), or
//!    Sequential Function Chart (SFC) programs compile to the same [`Stmt`] / [`Expr`] IR and
//!    evaluate top-to-bottom against the latched image so no mid-scan tearing occurs.
//! 3. **Output-image commit (`DO`/`AO`)**: Computed working variables are latched into `output_image`,
//!    optionally gated to safe defaults when `safety_gate` is enabled and `safety_ok == false`,
//!    filtered through any output-side [`FaultSpec`] overrides, and converted back to physical actuator
//!    commands.

use crate::plc::fb::FunctionBlock;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

/// Scalar PLC data type (mirrors `omp_cad::PlcIoType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum PlcType {
    #[default]
    #[serde(alias = "bool", alias = "Bool")]
    Bool,
    #[serde(alias = "int", alias = "Int", alias = "DINT", alias = "dint")]
    Int,
    #[serde(alias = "real", alias = "Real", alias = "LREAL", alias = "lreal", alias = "float")]
    Real,
}

impl PlcType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::Int => "INT",
            Self::Real => "REAL",
        }
    }
}

/// PLC I/O signal direction (mirrors `omp_cad::PlcIoDir`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum IoDir {
    #[default]
    #[serde(alias = "di", alias = "Di")]
    Di,
    #[serde(alias = "do", alias = "Do")]
    Do,
    #[serde(alias = "ai", alias = "Ai")]
    Ai,
    #[serde(alias = "ao", alias = "Ao")]
    Ao,
}

impl IoDir {
    pub fn is_input(self) -> bool {
        matches!(self, Self::Di | Self::Ai)
    }

    pub fn is_output(self) -> bool {
        matches!(self, Self::Do | Self::Ao)
    }

    pub fn is_digital(self) -> bool {
        matches!(self, Self::Di | Self::Do)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Di => "DI",
            Self::Do => "DO",
            Self::Ai => "AI",
            Self::Ao => "AO",
        }
    }
}

/// Strongly-typed IEC 61131-3 scalar runtime value.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PlcValue {
    Bool(bool),
    Int(i64),
    Real(f64),
}

impl Default for PlcValue {
    fn default() -> Self {
        Self::Bool(false)
    }
}

impl PlcValue {
    pub fn zero(ty: PlcType) -> Self {
        match ty {
            PlcType::Bool => Self::Bool(false),
            PlcType::Int => Self::Int(0),
            PlcType::Real => Self::Real(0.0),
        }
    }

    pub fn from_f64_typed(ty: PlcType, v: f64, threshold: f64) -> Self {
        let val = if v.is_finite() { v } else { 0.0 };
        match ty {
            PlcType::Bool => Self::Bool(val >= threshold),
            PlcType::Int => Self::Int(val.round() as i64),
            PlcType::Real => Self::Real(val),
        }
    }

    pub fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Int(i) => i != 0,
            Self::Real(r) => r.abs() > 1e-12 && r.is_finite(),
        }
    }

    pub fn as_int(self) -> i64 {
        match self {
            Self::Bool(b) => i64::from(b),
            Self::Int(i) => i,
            Self::Real(r) => {
                if r.is_finite() {
                    r.round() as i64
                } else {
                    0
                }
            }
        }
    }

    pub fn as_real(self) -> f64 {
        match self {
            Self::Bool(b) => if b { 1.0 } else { 0.0 },
            Self::Int(i) => i as f64,
            Self::Real(r) => if r.is_finite() { r } else { 0.0 },
        }
    }

    pub fn coerce(self, ty: PlcType) -> Self {
        match ty {
            PlcType::Bool => Self::Bool(self.as_bool()),
            PlcType::Int => Self::Int(self.as_int()),
            PlcType::Real => Self::Real(self.as_real()),
        }
    }
}

fn default_one() -> f64 {
    1.0
}

fn default_half() -> f64 {
    0.5
}

/// Binding between one named PLC I/O tag and a model component channel or driven input attribute.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IoBinding {
    pub tag: String,
    pub dir: IoDir,
    #[serde(default)]
    pub data_type: PlcType,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub default_val: f64,
    #[serde(default)]
    pub description: String,
    /// Target model component name (`""` for standalone interlock tests).
    #[serde(default)]
    pub target_component: String,
    /// Measured channel name (for `DI`/`AI`) or driven attribute key (for `DO`/`AO`).
    #[serde(default)]
    pub target_channel: String,
    /// Linear scaling gain applied on input (`eng = scale * raw + offset`) or output (`plant = scale * plc + offset`).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Linear offset applied with `scale`.
    #[serde(default)]
    pub offset: f64,
    /// Boolean decision threshold for `DI` conversion (`val >= threshold` => `true`).
    #[serde(default = "default_half")]
    pub threshold: f64,
}

impl IoBinding {
    /// Returns the OMP `'Component | channel'` spec string if both fields are populated.
    pub fn omp_spec(&self) -> Option<String> {
        let comp = self.target_component.trim();
        let ch = self.target_channel.trim();
        if comp.is_empty() || ch.is_empty() {
            None
        } else {
            Some(format!("{comp} | {ch}"))
        }
    }
}

/// Fault-injection mode applied to an I/O tag during `[t_start, t_end]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultMode {
    /// Forces a digital tag high (`true`) or analog tag to `1.0`.
    StuckHigh,
    /// Forces a digital tag low (`false`) or analog tag to `0.0`.
    StuckLow,
    /// Simulates a broken wire / open circuit (`false` / `0.0`).
    OpenCircuit,
    /// Forces a tag to an explicit numeric value (`value` field on [`FaultSpec`]).
    ForceValue,
    /// Inverts boolean state (`!x`) or negates numeric value (`-x`).
    Invert,
    /// Delays the signal by `delay_scans` PLC scan cycles.
    DelayScans,
}

/// Timed fault-injection descriptor evaluated inside the PLC scan cycle.
///
/// Example JSON:
/// `[{"tag": "zone_2_pe", "mode": "stuck_high", "t_start": 2.0, "t_end": 5.0}]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaultSpec {
    pub tag: String,
    pub mode: FaultMode,
    /// Activation start time [s] (inclusive).
    #[serde(default)]
    pub t_start: f64,
    /// Optional deactivation end time [s] (inclusive; `None` = latched until end of run).
    #[serde(default)]
    pub t_end: Option<f64>,
    /// Numeric value used when `mode == FaultMode::ForceValue`.
    #[serde(default)]
    pub value: Option<f64>,
    /// Number of scan cycles to delay when `mode == FaultMode::DelayScans`.
    #[serde(default)]
    pub delay_scans: usize,
}

impl FaultSpec {
    /// Returns `true` when this fault is active at simulation time `t_s` [s].
    pub fn is_active(&self, t_s: f64) -> bool {
        let after_start = t_s + 1e-12 >= self.t_start;
        let before_end = self.t_end.is_none_or(|te| t_s <= te + 1e-12);
        after_start && before_end
    }
}

/// Unary operator in PLC IR expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnaryOp {
    Not,
    Neg,
}

/// Binary operator in PLC IR expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp {
    And,
    Or,
    Xor,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Pure expression tree evaluated against the latched PLC variable store and FB outputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    Lit(PlcValue),
    Var(String),
    FbField {
        instance: String,
        field: String,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    FuncCall {
        name: String,
        args: Vec<Expr>,
    },
}

/// Variable declaration in [`ProgramIr`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VarDecl {
    pub name: String,
    pub data_type: PlcType,
    pub initial: PlcValue,
}

/// Function block declaration in [`ProgramIr`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FbDecl {
    pub instance: String,
    pub kind: String,
}

/// Imperative statement in [`ProgramIr`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Stmt {
    Assign {
        target: String,
        expr: Expr,
    },
    SetFbInput {
        instance: String,
        field: String,
        expr: Expr,
    },
    CallFb {
        instance: String,
        kind: Option<String>,
        inputs: Vec<(String, Expr)>,
    },
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
    },
    Case {
        selector: Expr,
        arms: Vec<(Vec<i64>, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
    },
    /// Records per-rung energization for live Ladder monitoring (`rung_states[index]` + `rung_mask`).
    RungMark {
        index: usize,
        label: String,
        power_expr: Expr,
    },
    /// Records the active SFC step ID and name for live SFC monitoring.
    SfcStepMark {
        step_id: i64,
        step_name: String,
    },
    Nop,
}

/// Compiled IEC 61131-3 program IR shared by ST, Ladder, and SFC frontends.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProgramIr {
    pub name: String,
    pub var_decls: Vec<VarDecl>,
    pub fb_decls: Vec<FbDecl>,
    pub stmts: Vec<Stmt>,
    /// Human-readable rung titles (indexed by rung index) for Ladder Monitor visualization.
    #[serde(default)]
    pub rung_labels: Vec<String>,
    /// Step ID -> step name mapping for SFC Monitor visualization.
    #[serde(default)]
    pub sfc_step_names: BTreeMap<i64, String>,
}

/// Diagnostic and live-visualization snapshot produced at the end of each PLC scan cycle.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScanTrace {
    pub scan_count: u64,
    pub t_s: f64,
    pub dt_s: f64,
    /// Host execution wall time for this scan [ms].
    pub exec_ms: f64,
    /// Cumulative count of scans whose wall time (or elapsed `dt_s`) exceeded `watchdog_s`.
    pub overrun_count: u64,
    /// Aggregate safety health flag (`true` if no safety relay is tripped and `safety_ok` tag is not false).
    pub safety_ok: bool,
    /// Bitmask of energized Ladder rungs (`bit i = rung i energized`, up to 52 rungs in IEEE-754 f64).
    pub rung_mask: u64,
    /// Per-rung energization states.
    pub rung_states: Vec<bool>,
    /// Currently active SFC step ID (`-1` if not running an SFC program).
    pub active_sfc_step: i64,
    /// Currently active SFC step name (empty if none).
    pub active_sfc_step_name: String,
    /// Active fault tags applied during this scan.
    pub active_faults: Vec<String>,
    /// Snapshot of timer elapsed times (`instance -> ET [s]`).
    pub timer_et_s: BTreeMap<String, f64>,
    /// Snapshot of counter current values (`instance -> CV`).
    pub counter_cv: BTreeMap<String, i64>,
    /// Snapshot of all bound I/O tag values after output commit.
    pub io_snapshot: BTreeMap<String, PlcValue>,
}

/// Stateful cyclic-scan PLC execution engine.
#[derive(Clone, Debug)]
pub struct PlcRuntime {
    pub program: ProgramIr,
    pub vars: BTreeMap<String, PlcValue>,
    pub var_types: BTreeMap<String, PlcType>,
    pub input_image: BTreeMap<String, PlcValue>,
    pub output_image: BTreeMap<String, PlcValue>,
    pub bindings: Vec<IoBinding>,
    pub fbs: BTreeMap<String, FunctionBlock>,
    pub faults: Vec<FaultSpec>,
    /// Nominal scan cycle period [s].
    pub scan_period_s: f64,
    /// Watchdog limit [s] (default `5 * scan_period_s`).
    pub watchdog_s: f64,
    /// When true, forces all `DO`/`AO` outputs to `default_val` whenever `safety_ok == false`.
    pub safety_gate: bool,
    pub scan_count: u64,
    pub overrun_count: u64,
    pub last_trace: ScanTrace,
    delay_queues: BTreeMap<String, VecDeque<PlcValue>>,
}

impl PlcRuntime {
    /// Construct a new cyclic-scan runtime from a compiled [`ProgramIr`] and I/O bindings.
    pub fn new(
        program: ProgramIr,
        bindings: Vec<IoBinding>,
        faults: Vec<FaultSpec>,
        scan_period_s: f64,
        watchdog_s: f64,
        safety_gate: bool,
    ) -> Result<Self, String> {
        let mut fbs = BTreeMap::new();
        for decl in &program.fb_decls {
            let fb = FunctionBlock::from_kind(&decl.kind)?;
            fbs.insert(decl.instance.clone(), fb);
        }
        let mut rt = Self {
            program,
            vars: BTreeMap::new(),
            var_types: BTreeMap::new(),
            input_image: BTreeMap::new(),
            output_image: BTreeMap::new(),
            bindings,
            fbs,
            faults,
            scan_period_s: scan_period_s.max(1e-6),
            watchdog_s: watchdog_s.max(1e-6),
            safety_gate,
            scan_count: 0,
            overrun_count: 0,
            last_trace: ScanTrace {
                safety_ok: true,
                active_sfc_step: -1,
                ..ScanTrace::default()
            },
            delay_queues: BTreeMap::new(),
        };
        rt.reset();
        Ok(rt)
    }

    /// Reset all variables, function blocks, images, timers, and diagnostics to power-up state.
    pub fn reset(&mut self) {
        self.vars.clear();
        self.var_types.clear();
        self.input_image.clear();
        self.output_image.clear();
        self.delay_queues.clear();

        for decl in &self.program.var_decls {
            self.var_types.insert(decl.name.clone(), decl.data_type);
            self.vars.insert(decl.name.clone(), decl.initial);
        }
        for b in &self.bindings {
            let init = PlcValue::from_f64_typed(b.data_type, b.default_val, b.threshold);
            self.var_types.entry(b.tag.clone()).or_insert(b.data_type);
            self.vars.entry(b.tag.clone()).or_insert(init);
            if b.dir.is_input() {
                self.input_image.insert(b.tag.clone(), init);
            } else {
                self.output_image.insert(b.tag.clone(), init);
            }
        }
        for fb in self.fbs.values_mut() {
            fb.reset();
        }
        self.scan_count = 0;
        self.overrun_count = 0;
        self.last_trace = ScanTrace {
            safety_ok: true,
            rung_states: vec![false; self.program.rung_labels.len()],
            active_sfc_step: -1,
            ..ScanTrace::default()
        };
    }

    /// Execute one full IEC 61131-3 scan cycle:
    /// 1. Input-image latch + input fault overrides
    /// 2. Program IR evaluation
    /// 3. Safety check + output-image commit + output fault overrides
    pub fn scan(&mut self, t_s: f64, dt_s: f64, ext_inputs: &BTreeMap<String, f64>) -> ScanTrace {
        let wall_start = Instant::now();
        let dt = dt_s.max(0.0);
        let mut active_faults = Vec::new();

        // Phase 1: Input-image latch (DI/AI)
        // Store scan time variables for SFC/ST expressions (`__scan_dt`, `__sim_time`).
        self.vars.insert("__scan_dt".into(), PlcValue::Real(dt));
        self.vars.insert("__sim_time".into(), PlcValue::Real(t_s));

        let bindings = self.bindings.clone();
        for b in &bindings {
            if !b.dir.is_input() {
                continue;
            }
            let raw = ext_inputs.get(&b.tag).copied().unwrap_or(b.default_val);
            let scaled = if raw.is_finite() { b.scale * raw + b.offset } else { b.default_val };
            let mut val = PlcValue::from_f64_typed(b.data_type, scaled, b.threshold);
            val = self.apply_faults(&b.tag, b.data_type, b.threshold, val, t_s, &mut active_faults);
            self.input_image.insert(b.tag.clone(), val);
            self.vars.insert(b.tag.clone(), val);
        }
        // Also allow fault injection on unbound input variables provided in `ext_inputs`.
        for (tag, &raw) in ext_inputs {
            if self.bindings.iter().any(|b| &b.tag == tag && b.dir.is_input()) {
                continue;
            }
            let ty = self.var_types.get(tag).copied().unwrap_or(PlcType::Real);
            let mut val = PlcValue::from_f64_typed(ty, raw, 0.5);
            val = self.apply_faults(tag, ty, 0.5, val, t_s, &mut active_faults);
            self.input_image.insert(tag.clone(), val);
            self.vars.insert(tag.clone(), val);
        }

        // Phase 2: Deterministic program IR evaluation
        let mut rung_states = vec![false; self.program.rung_labels.len()];
        let mut rung_mask: u64 = 0;
        let mut active_sfc_step: i64 = -1;
        let mut active_sfc_step_name = String::new();

        let stmts = self.program.stmts.clone();
        self.eval_block(
            &stmts,
            dt,
            &mut rung_states,
            &mut rung_mask,
            &mut active_sfc_step,
            &mut active_sfc_step_name,
        );

        // Evaluate aggregate safety status from SafetyRelay instances and explicit `safety_ok` tag.
        let mut safety_ok = true;
        let mut has_safety_fb = false;
        for fb in self.fbs.values() {
            if let FunctionBlock::SafetyRelay(sr) = fb {
                has_safety_fb = true;
                if !sr.safe_ok || sr.fault {
                    safety_ok = false;
                }
            }
        }
        if let Some(v) = self.vars.get("safety_ok") {
            if !v.as_bool() {
                safety_ok = false;
            }
        } else if has_safety_fb {
            self.vars.insert("safety_ok".into(), PlcValue::Bool(safety_ok));
        }

        // Phase 3: Output-image commit (DO/AO) with optional safety gate & output fault overrides
        for b in &bindings {
            if !b.dir.is_output() {
                continue;
            }
            let mut val = if self.safety_gate && !safety_ok {
                PlcValue::from_f64_typed(b.data_type, b.default_val, b.threshold)
            } else {
                self.vars
                    .get(&b.tag)
                    .copied()
                    .unwrap_or_else(|| PlcValue::from_f64_typed(b.data_type, b.default_val, b.threshold))
                    .coerce(b.data_type)
            };
            val = self.apply_faults(&b.tag, b.data_type, b.threshold, val, t_s, &mut active_faults);
            self.output_image.insert(b.tag.clone(), val);
            self.vars.insert(b.tag.clone(), val);
        }

        // Diagnostics & trace assembly
        self.scan_count += 1;
        let exec_s = wall_start.elapsed().as_secs_f64();
        if exec_s > self.watchdog_s {
            self.overrun_count += 1;
        }
        let mut timer_et_s = BTreeMap::new();
        let mut counter_cv = BTreeMap::new();
        for (name, fb) in &self.fbs {
            if let Some((et, _pt)) = fb.timer_status() {
                timer_et_s.insert(name.clone(), et);
            }
            if let Some((cv, _pv)) = fb.counter_status() {
                counter_cv.insert(name.clone(), cv);
            }
        }
        let mut io_snapshot = BTreeMap::new();
        for b in &self.bindings {
            let val = if b.dir.is_input() {
                self.input_image.get(&b.tag).copied()
            } else {
                self.output_image.get(&b.tag).copied()
            }
            .unwrap_or_else(|| PlcValue::zero(b.data_type));
            io_snapshot.insert(b.tag.clone(), val);
        }

        let trace = ScanTrace {
            scan_count: self.scan_count,
            t_s,
            dt_s: dt,
            exec_ms: exec_s * 1e3,
            overrun_count: self.overrun_count,
            safety_ok,
            rung_mask,
            rung_states,
            active_sfc_step,
            active_sfc_step_name,
            active_faults,
            timer_et_s,
            counter_cv,
            io_snapshot,
        };
        self.last_trace = trace.clone();
        trace
    }

    /// Physical plant output commands (`tag -> scale * plc_val + offset`) from the committed `output_image`.
    pub fn committed_outputs_f64(&self) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        for b in &self.bindings {
            if !b.dir.is_output() {
                continue;
            }
            let plc_v = self
                .output_image
                .get(&b.tag)
                .copied()
                .map(PlcValue::as_real)
                .unwrap_or(b.default_val);
            out.insert(b.tag.clone(), b.scale * plc_v + b.offset);
        }
        out
    }

    fn apply_faults(
        &mut self,
        tag: &str,
        ty: PlcType,
        threshold: f64,
        mut val: PlcValue,
        t_s: f64,
        active_faults: &mut Vec<String>,
    ) -> PlcValue {
        for fault in &self.faults {
            if fault.tag != tag || !fault.is_active(t_s) {
                continue;
            }
            active_faults.push(tag.to_string());
            val = match fault.mode {
                FaultMode::StuckHigh => match ty {
                    PlcType::Bool => PlcValue::Bool(true),
                    PlcType::Int => PlcValue::Int(1),
                    PlcType::Real => PlcValue::Real(fault.value.unwrap_or(1.0)),
                },
                FaultMode::StuckLow | FaultMode::OpenCircuit => PlcValue::zero(ty),
                FaultMode::ForceValue => {
                    PlcValue::from_f64_typed(ty, fault.value.unwrap_or(0.0), threshold)
                }
                FaultMode::Invert => match val {
                    PlcValue::Bool(b) => PlcValue::Bool(!b),
                    PlcValue::Int(i) => PlcValue::Int(-i),
                    PlcValue::Real(r) => PlcValue::Real(-r),
                },
                FaultMode::DelayScans => {
                    let n = fault.delay_scans;
                    if n == 0 {
                        val
                    } else {
                        let q = self.delay_queues.entry(tag.to_string()).or_default();
                        q.push_back(val);
                        if q.len() > n {
                            q.pop_front().unwrap_or(val)
                        } else {
                            PlcValue::zero(ty)
                        }
                    }
                }
            };
        }
        val
    }

    fn eval_block(
        &mut self,
        stmts: &[Stmt],
        dt_s: f64,
        rung_states: &mut Vec<bool>,
        rung_mask: &mut u64,
        active_sfc_step: &mut i64,
        active_sfc_step_name: &mut String,
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::Assign { target, expr } => {
                    let v = self.eval_expr(expr);
                    let coerced = match self.var_types.get(target).copied() {
                        Some(ty) => v.coerce(ty),
                        None => v,
                    };
                    self.vars.insert(target.clone(), coerced);
                }
                Stmt::SetFbInput { instance, field, expr } => {
                    let v = self.eval_expr(expr);
                    if let Some(fb) = self.fbs.get_mut(instance) {
                        let _ = fb.set_input(field, v);
                    }
                }
                Stmt::CallFb { instance, kind, inputs } => {
                    let evaled: Vec<(String, PlcValue)> = inputs
                        .iter()
                        .map(|(k, e)| (k.clone(), self.eval_expr(e)))
                        .collect();
                    if !self.fbs.contains_key(instance) {
                        if let Some(k) = kind {
                            if let Ok(fb) = FunctionBlock::from_kind(k) {
                                self.fbs.insert(instance.clone(), fb);
                            }
                        }
                    }
                    if let Some(fb) = self.fbs.get_mut(instance) {
                        for (pin, val) in evaled {
                            let _ = fb.set_input(&pin, val);
                        }
                        fb.step(dt_s);
                    }
                }
                Stmt::If { branches, else_body } => {
                    let mut matched = false;
                    for (cond, body) in branches {
                        if self.eval_expr(cond).as_bool() {
                            self.eval_block(
                                body,
                                dt_s,
                                rung_states,
                                rung_mask,
                                active_sfc_step,
                                active_sfc_step_name,
                            );
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        self.eval_block(
                            else_body,
                            dt_s,
                            rung_states,
                            rung_mask,
                            active_sfc_step,
                            active_sfc_step_name,
                        );
                    }
                }
                Stmt::Case { selector, arms, else_body } => {
                    let sel = self.eval_expr(selector).as_int();
                    let mut matched = false;
                    for (labels, body) in arms {
                        if labels.contains(&sel) {
                            self.eval_block(
                                body,
                                dt_s,
                                rung_states,
                                rung_mask,
                                active_sfc_step,
                                active_sfc_step_name,
                            );
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        self.eval_block(
                            else_body,
                            dt_s,
                            rung_states,
                            rung_mask,
                            active_sfc_step,
                            active_sfc_step_name,
                        );
                    }
                }
                Stmt::RungMark { index, label: _, power_expr } => {
                    let pwr = self.eval_expr(power_expr).as_bool();
                    if *index >= rung_states.len() {
                        rung_states.resize(*index + 1, false);
                    }
                    rung_states[*index] = pwr;
                    if *index < 52 {
                        if pwr {
                            *rung_mask |= 1u64 << *index;
                        } else {
                            *rung_mask &= !(1u64 << *index);
                        }
                    }
                }
                Stmt::SfcStepMark { step_id, step_name } => {
                    *active_sfc_step = *step_id;
                    *active_sfc_step_name = step_name.clone();
                }
                Stmt::Nop => {}
            }
        }
    }

    pub fn eval_expr(&self, expr: &Expr) -> PlcValue {
        match expr {
            Expr::Lit(v) => *v,
            Expr::Var(name) => self.vars.get(name).copied().unwrap_or(PlcValue::Bool(false)),
            Expr::FbField { instance, field } => self
                .fbs
                .get(instance)
                .and_then(|fb| fb.get_field(field))
                .unwrap_or(PlcValue::Bool(false)),
            Expr::Unary { op, expr } => {
                let v = self.eval_expr(expr);
                match op {
                    UnaryOp::Not => PlcValue::Bool(!v.as_bool()),
                    UnaryOp::Neg => match v {
                        PlcValue::Int(i) => PlcValue::Int(-i),
                        _ => PlcValue::Real(-v.as_real()),
                    },
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                let a = self.eval_expr(lhs);
                let b = self.eval_expr(rhs);
                match op {
                    BinaryOp::And => PlcValue::Bool(a.as_bool() && b.as_bool()),
                    BinaryOp::Or => PlcValue::Bool(a.as_bool() || b.as_bool()),
                    BinaryOp::Xor => PlcValue::Bool(a.as_bool() ^ b.as_bool()),
                    BinaryOp::Add => match (a, b) {
                        (PlcValue::Int(x), PlcValue::Int(y)) => PlcValue::Int(x.saturating_add(y)),
                        _ => PlcValue::Real(a.as_real() + b.as_real()),
                    },
                    BinaryOp::Sub => match (a, b) {
                        (PlcValue::Int(x), PlcValue::Int(y)) => PlcValue::Int(x.saturating_sub(y)),
                        _ => PlcValue::Real(a.as_real() - b.as_real()),
                    },
                    BinaryOp::Mul => match (a, b) {
                        (PlcValue::Int(x), PlcValue::Int(y)) => PlcValue::Int(x.saturating_mul(y)),
                        _ => PlcValue::Real(a.as_real() * b.as_real()),
                    },
                    BinaryOp::Div => {
                        let d = b.as_real();
                        if d.abs() <= 1e-15 {
                            PlcValue::Real(0.0)
                        } else {
                            PlcValue::Real(a.as_real() / d)
                        }
                    }
                    BinaryOp::Mod => {
                        let d = b.as_int();
                        if d == 0 {
                            PlcValue::Int(0)
                        } else {
                            PlcValue::Int(a.as_int() % d)
                        }
                    }
                    BinaryOp::Eq => match (a, b) {
                        (PlcValue::Bool(x), PlcValue::Bool(y)) => PlcValue::Bool(x == y),
                        (PlcValue::Int(x), PlcValue::Int(y)) => PlcValue::Bool(x == y),
                        _ => PlcValue::Bool((a.as_real() - b.as_real()).abs() <= 1e-12),
                    },
                    BinaryOp::Ne => match (a, b) {
                        (PlcValue::Bool(x), PlcValue::Bool(y)) => PlcValue::Bool(x != y),
                        (PlcValue::Int(x), PlcValue::Int(y)) => PlcValue::Bool(x != y),
                        _ => PlcValue::Bool((a.as_real() - b.as_real()).abs() > 1e-12),
                    },
                    BinaryOp::Lt => PlcValue::Bool(a.as_real() < b.as_real()),
                    BinaryOp::Le => PlcValue::Bool(a.as_real() <= b.as_real()),
                    BinaryOp::Gt => PlcValue::Bool(a.as_real() > b.as_real()),
                    BinaryOp::Ge => PlcValue::Bool(a.as_real() >= b.as_real()),
                }
            }
            Expr::FuncCall { name, args } => {
                let vals: Vec<PlcValue> = args.iter().map(|a| self.eval_expr(a)).collect();
                match name.to_ascii_uppercase().as_str() {
                    "ABS" => PlcValue::Real(vals.first().copied().map_or(0.0, |v| v.as_real().abs())),
                    "SQRT" => PlcValue::Real(
                        vals.first().copied().map_or(0.0, |v| v.as_real().max(0.0).sqrt()),
                    ),
                    "MIN" => {
                        let v = vals
                            .iter()
                            .map(|x| x.as_real())
                            .fold(f64::INFINITY, f64::min);
                        PlcValue::Real(if v.is_finite() { v } else { 0.0 })
                    }
                    "MAX" => {
                        let v = vals
                            .iter()
                            .map(|x| x.as_real())
                            .fold(f64::NEG_INFINITY, f64::max);
                        PlcValue::Real(if v.is_finite() { v } else { 0.0 })
                    }
                    "LIMIT" => {
                        // IEC 61131-3 LIMIT(MN, IN, MX)
                        let mn = vals.first().copied().map_or(0.0, PlcValue::as_real);
                        let x = vals.get(1).copied().map_or(0.0, PlcValue::as_real);
                        let mx = vals.get(2).copied().map_or(mn, PlcValue::as_real);
                        PlcValue::Real(x.clamp(mn.min(mx), mn.max(mx)))
                    }
                    "SEL" => {
                        // IEC 61131-3 SEL(G, IN0, IN1)
                        let g = vals.first().copied().is_some_and(PlcValue::as_bool);
                        if g {
                            vals.get(2).copied().unwrap_or(PlcValue::Real(0.0))
                        } else {
                            vals.get(1).copied().unwrap_or(PlcValue::Real(0.0))
                        }
                    }
                    "REAL_TO_INT" | "BOOL_TO_INT" => {
                        PlcValue::Int(vals.first().copied().map_or(0, PlcValue::as_int))
                    }
                    "INT_TO_REAL" | "BOOL_TO_REAL" => {
                        PlcValue::Real(vals.first().copied().map_or(0.0, PlcValue::as_real))
                    }
                    "REAL_TO_BOOL" | "INT_TO_BOOL" => {
                        PlcValue::Bool(vals.first().copied().is_some_and(PlcValue::as_bool))
                    }
                    _ => PlcValue::Real(0.0),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_injection_stuck_high_and_window_recovery() {
        let ir = ProgramIr {
            name: "fault_test".into(),
            var_decls: vec![
                VarDecl { name: "zone_2_pe".into(), data_type: PlcType::Bool, initial: PlcValue::Bool(false) },
                VarDecl { name: "motor_cmd".into(), data_type: PlcType::Bool, initial: PlcValue::Bool(false) },
            ],
            fb_decls: vec![],
            stmts: vec![Stmt::Assign {
                target: "motor_cmd".into(),
                expr: Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(Expr::Var("zone_2_pe".into())),
                },
            }],
            rung_labels: vec![],
            sfc_step_names: BTreeMap::new(),
        };
        let bindings = vec![
            IoBinding {
                tag: "zone_2_pe".into(),
                dir: IoDir::Di,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "motor_cmd".into(),
                dir: IoDir::Do,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
        ];
        let faults: Vec<FaultSpec> = serde_json::from_str(
            r#"[{"tag": "zone_2_pe", "mode": "stuck_high", "t_start": 2.0, "t_end": 5.0}]"#,
        )
        .unwrap();
        let mut rt = PlcRuntime::new(ir, bindings, faults, 0.01, 0.05, false).unwrap();

        let mut ext = BTreeMap::new();
        ext.insert("zone_2_pe".into(), 0.0);

        let tr1 = rt.scan(1.0, 0.01, &ext);
        assert_eq!(tr1.io_snapshot["motor_cmd"], PlcValue::Bool(true));
        assert!(tr1.active_faults.is_empty());

        let tr2 = rt.scan(3.0, 0.01, &ext);
        assert_eq!(tr2.io_snapshot["zone_2_pe"], PlcValue::Bool(true));
        assert_eq!(tr2.io_snapshot["motor_cmd"], PlcValue::Bool(false));
        assert_eq!(tr2.active_faults, vec!["zone_2_pe".to_string()]);

        let tr3 = rt.scan(5.5, 0.01, &ext);
        assert_eq!(tr3.io_snapshot["zone_2_pe"], PlcValue::Bool(false));
        assert_eq!(tr3.io_snapshot["motor_cmd"], PlcValue::Bool(true));
    }
}

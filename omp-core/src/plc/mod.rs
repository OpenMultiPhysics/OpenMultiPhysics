//! Pure-Rust IEC 61131-3 Programmable Logic Controller (PLC) Digital-Twin & Virtual Commissioning
//! module (`ctl_plc` component).
//!
//! # Architecture
//! - [`ir`]: Unified cyclic-scan PLC IR (`ProgramIr`), typed value store (`PlcValue`), deterministic
//!   `input-image latch -> program eval -> output-image commit` execution (`PlcRuntime`), timed
//!   fault-injection overrides (`FaultSpec`), and scan diagnostics (`ScanTrace`).
//! - [`fb`]: IEC 61131-3 standard function blocks (`TON`, `TOF`, `TP`, `CTU`, `CTD`, `CTUD`,
//!   `R_TRIG`, `F_TRIG`, `SR`, `RS`), ISO 13849-1 Cat. 3/4 two-channel `SafetyRelay` with External
//!   Device Monitoring (EDM), discrete `PID`, and asymmetric `Ramp`.
//! - [`st`]: Pure-Rust Structured Text (ST) lexer, parser, and compiler to [`ir::ProgramIr`].
//! - [`ladder`]: Ladder Logic (LD) JSON and ASCII rung model compiling to [`ir::ProgramIr`] with
//!   per-rung energization tracing (`rung_mask`, `rung_states`).
//! - [`sfc`]: Sequential Function Chart (SFC) step/transition/action state machine compiling to
//!   [`ir::ProgramIr`] with active-step tracing (`active_sfc_step`).
//! - [`sil`]: Open-core [`sil::PlcIoBus`] trait, [`sil::InProcessPlcBus`], and local loopback
//!   (`127.0.0.1` / `::1` / `localhost` only) Modbus-TCP client/server for OpenPLC / SoftPLC SIL
//!   virtual commissioning.
//!
//! # Result Channels Emitted per `ctl_plc` Component
//! - `safety_ok` (`-`): `1.0` when all safety relays and the `safety_ok` flag are healthy, else `0.0`.
//! - `active_sfc_step` (`-`): Active SFC step ID (`-1` when not running an SFC program).
//! - `rung_mask` (`-`): Bitmask of energized Ladder rungs (`bit i` = rung `i`, up to 52 rungs).
//! - `scan_count` (`-`): Cumulative scan cycles executed.
//! - `scan_overruns` (`-`): Cumulative watchdog overruns.
//! - `scan_time_ms` (`ms`): Wall-clock execution time of the latest scan.
//! - `io:<tag>` (tag unit): Live latched value of every bound `DI`/`DO`/`AI`/`AO` signal.
//! - `tmr:<instance>.ET` (`s`): Live elapsed time of every timer function block.
//! - `cnt:<instance>.CV` (`-`): Live counter accumulator of every counter function block.

pub mod fb;
pub mod ir;
pub mod ladder;
pub mod sfc;
pub mod sil;
pub mod st;

pub use fb::{Ctd, Ctu, Ctud, DiscretePid, FTrig, FunctionBlock, RTrig, Ramp, Rs, SafetyRelay, Sr, Tof, Ton, Tp};
pub use ir::{
    BinaryOp, Expr, FaultMode, FaultSpec, FbDecl, IoBinding, IoDir, PlcRuntime, PlcType, PlcValue, ProgramIr,
    ScanTrace, Stmt, UnaryOp, VarDecl,
};
pub use ladder::{
    CompareOp, LadderCoil, LadderElement, LadderProgram, LadderRung, compile_ladder, compile_ladder_program,
    parse_ascii_ladder, parse_ladder,
};
pub use sfc::{
    SfcAction, SfcActionQualifier, SfcProgram, SfcStep, SfcTransition, compile_sfc, compile_sfc_program, parse_sfc,
    parse_sfc_text,
};
pub use sil::{
    InProcessPlcBus, LoopbackModbusTcpBus, LoopbackModbusTcpServer, ModbusFrame, ModbusFunction, ModbusMemoryBank,
    ModbusRegisterMap, PlcIoBus, validate_loopback_host,
};
pub use st::{StError, compile_st, parse_iec_time_literal, parse_st_expr};

use crate::assemble::{Built, Ctx, Probe, eval_probe};
use crate::comp_def::{Cat, CompDef, Dim};
use crate::control::TARGETS;
use crate::issue::Issue;
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::time::Duration;

/// PLC programming language / execution mode choices for `ctl_plc`.
pub const PLC_LANGS: &[&str] =
    &["Structured Text (ST)", "Ladder Logic (LD)", "Sequential Function Chart (SFC)", "Modbus-TCP SIL (127.0.0.1)"];

/// Standard V&V disclaimer for automated interlock verification reports.
pub const PLC_VV_DISCLAIMER: &str = "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.";

/// Returns `true` when `kind` is the `ctl_plc` component.
pub fn is_plc(kind: &str) -> bool {
    kind == "ctl_plc"
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_plc`.
    pub struct PlcParams {
        lang: choice("Language / Mode", "Program", PLC_LANGS, PLC_LANGS[0])
            .help("PLC execution mode: in-process IEC 61131-3 Structured Text (ST), Ladder Logic (LD), Sequential Function Chart (SFC), or local loopback Modbus-TCP SIL client (127.0.0.1 only) for OpenPLC / SoftPLC virtual commissioning."),
        program: text("PLC Program", "Program", "(* Default pass-through ST program *)\nsafety_ok := TRUE;")
            .help("IEC 61131-3 program source: ST statements/PROGRAM block, Ladder JSON or ASCII rungs ('RUNG ... -> (...)'), or SFC JSON/text ('STEP ... / TRANS ...')."),
        io_map: text("I/O Tag Bindings (JSON)", "I/O", "[]")
            .help("JSON array of IoBinding entries mapping PLC tags (DI/DO/AI/AO) to model channels ('target_component' + 'target_channel'). Auto-populated by bind_plc_io_profile() from SimReady assets."),
        scan_ms: num("Scan cycle period", "Timing", "ms", 10.0)
            .help("Cyclic PLC scan period T_scan [ms] (input latch -> program eval -> output commit)."),
        watchdog_ms: num("Scan watchdog limit", "Timing", "ms", 50.0)
            .help("Scan execution watchdog threshold [ms]; scans exceeding this increment scan_overruns."),
        faults: text("Fault Injection (JSON)", "Faults", "[]")
            .help("JSON array of timed fault overrides, e.g. [{\"tag\": \"zone_2_pe\", \"mode\": \"stuck_high\", \"t_start\": 2.0, \"t_end\": 5.0}]. Modes: stuck_high, stuck_low, open_circuit, force_value, invert, delay_scans."),
        safety_gate: boolean("Fail-safe output gate on safety_ok=false", "Safety", false)
            .help("When enabled, forces all bound DO/AO outputs to their safe default_val whenever safety_ok is false."),
        emit_io_channels: boolean("Emit per-tag I/O result channels", "Diagnostics", true)
            .help("Record io:<tag>, tmr:<inst>.ET, and cnt:<inst>.CV channels in CaseResult."),
        sil_host: text("Modbus-TCP SIL host (loopback only)", "SIL", "127.0.0.1")
            .when("lang", &PLC_LANGS[3..4])
            .help("Local loopback address only (127.0.0.1, ::1, or localhost) for OpenPLC / SoftPLC SIL commissioning."),
        sil_port: int("Modbus-TCP SIL port", "SIL", 502)
            .when("lang", &PLC_LANGS[3..4])
            .help("Local TCP port of the loopback SoftPLC / OpenPLC Modbus-TCP server."),
        sil_unit_id: int("Modbus-TCP unit ID", "SIL", 1)
            .when("lang", &PLC_LANGS[3..4])
            .help("Modbus unit / slave identifier (1..247)."),
    }
}

/// Component library definition for `ctl_plc`.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: "ctl_plc",
        name: "PLC Controller (IEC 61131-3)",
        dim: Dim::D0,
        cat: Cat::Electric,
        also: &[Dim::D3],
        icon: "PLC",
        chrono: "Cyclic-scan IEC 61131-3 PLC (ST / Ladder / SFC / loopback Modbus-TCP SIL) with standard FBs, two-channel safety relay, and timed fault injection",
        description: "Pure-Rust IEC 61131-3 Programmable Logic Controller (PLC) digital twin for virtual commissioning across physics domains. Executes deterministic cyclic scans (input-image latch -> program evaluation -> output-image commit) every scan_ms milliseconds, reading DI/AI channels ('Component | channel') and driving DO/AO component inputs across mechanics, circuits, thermal, hydraulics, gas, refrigerant, and robotics. Supports Structured Text (ST), Ladder Logic (LD) with per-rung energization trace, Sequential Function Charts (SFC) with active-step trace, standard IEC 61131-3 function blocks (TON, TOF, TP, CTU, CTD, CTUD, R_TRIG, F_TRIG, SR, RS, SafetyRelay, PID, Ramp), timed fault injection for CaseSetup safety sweeps, SimReady PlcIoProfile auto-wiring, standalone interlock verification, and local loopback Modbus-TCP (127.0.0.1) SIL co-simulation. Channels: safety_ok, active_sfc_step, rung_mask, scan_count, scan_overruns, scan_time_ms, io:<tag>, tmr:<inst>.ET, cnt:<inst>.CV.",
        interfaces: vec![],
        params: PlcParams::param_defs(),
    }]
}

/// Per-attribute help overrides for `ctl_plc` (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `ctl_plc`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    let n = notes(kind);
    (!n.is_empty()).then_some(n)
}

/// Detailed component reference text shown in the documentation browser (`docs.rs`).
pub fn notes(kind: &str) -> &'static str {
    if !is_plc(kind) {
        return "";
    }
    "IEC 61131-3 cyclic-scan PLC digital twin (`ctl_plc`): samples bound DI/AI plant channels at fixed period `scan_ms`, applies any active `faults` injection windows, evaluates the compiled ST / Ladder / SFC program (or exchanges with a local `127.0.0.1` Modbus-TCP SoftPLC), and commits DO/AO actuator commands to any target listed in `control::TARGETS`.\n\n\
- Auto-wiring: `bind_plc_io_profile(plc_comp, &asset.plc_io, prefix)` appends every `PlcIoSignal` of a SimReady asset into `io_map`.\n\
- Standard function blocks: `TON`, `TOF`, `TP`, `CTU`, `CTD`, `CTUD`, `R_TRIG`, `F_TRIG`, `SR`, `RS`, `SafetyRelay` (ISO 13849-1 Cat. 3/4 two-channel E-stop + EDM + discrepancy timer + monitored manual reset), `PID`, and `Ramp`.\n\
- Fault injection (`faults` JSON): `[{\"tag\": \"zone_2_pe\", \"mode\": \"stuck_high\", \"t_start\": 2.0, \"t_end\": 5.0}]` (modes: `stuck_high`, `stuck_low`, `open_circuit`, `force_value`, `invert`, `delay_scans`).\n\
- Standalone interlock runs: a model containing only `ctl_plc` (with empty `target_component`) runs directly without 3D bodies for rapid interlock and recovery verification.\n\
- Channels: `safety_ok`, `active_sfc_step`, `rung_mask`, `scan_count`, `scan_overruns`, `scan_time_ms`, plus per-tag `io:<tag>`, timer `tmr:<inst>.ET` [s], and counter `cnt:<inst>.CV`."
}

/// Automatically binds every [`omp_cad::PlcIoSignal`] in a SimReady asset's [`omp_cad::PlcIoProfile`]
/// onto a `ctl_plc` component's `io_map` JSON attribute.
///
/// - Applies `prefix` to each tag (and to non-empty `target_component` names not already prefixed),
///   normalizing separator boundaries so `"zone1"` and `"zone1_"` both yield `"zone1_<tag>"`.
/// - Preserves existing bindings for other tags so multiple SimReady assets can be bound onto a
///   single PLC without overwriting one another (re-binding the same tag updates it in place).
/// - Updates `scan_ms` when `profile.scan_ms > 0.0` (taking the minimum if a slower period was set).
pub fn bind_plc_io_profile(plc_comp: &mut Component, profile: &omp_cad::PlcIoProfile, prefix: &str) {
    let mut bindings = parse_io_map_param(plc_comp).unwrap_or_default();
    let norm_prefix = normalize_prefix(prefix);

    for sig in &profile.signals {
        let tag = if norm_prefix.is_empty() {
            sig.tag.clone()
        } else if sig.tag.starts_with(&norm_prefix) {
            sig.tag.clone()
        } else {
            format!("{norm_prefix}{}", sig.tag)
        };
        let target_component = if sig.target_component.trim().is_empty() {
            String::new()
        } else if norm_prefix.is_empty() || sig.target_component.starts_with(&norm_prefix) {
            sig.target_component.clone()
        } else {
            format!("{norm_prefix}{}", sig.target_component)
        };

        let dir = match sig.dir {
            omp_cad::PlcIoDir::Di => IoDir::Di,
            omp_cad::PlcIoDir::Do => IoDir::Do,
            omp_cad::PlcIoDir::Ai => IoDir::Ai,
            omp_cad::PlcIoDir::Ao => IoDir::Ao,
        };
        let data_type = match sig.data_type {
            omp_cad::PlcIoType::Bool => PlcType::Bool,
            omp_cad::PlcIoType::Int => PlcType::Int,
            omp_cad::PlcIoType::Real => PlcType::Real,
        };

        let binding = IoBinding {
            tag: tag.clone(),
            dir,
            data_type,
            unit: sig.unit.clone(),
            default_val: sig.default_val,
            description: sig.description.clone(),
            target_component,
            target_channel: sig.target_channel.clone(),
            scale: 1.0,
            offset: 0.0,
            threshold: 0.5,
        };

        if let Some(existing) = bindings.iter_mut().find(|b| b.tag == tag) {
            *existing = binding;
        } else {
            bindings.push(binding);
        }
    }

    if let Ok(json_str) = serde_json::to_string_pretty(&bindings) {
        plc_comp.params.insert("io_map".into(), Value::Text(json_str));
    }

    if profile.scan_ms > 0.0 && profile.scan_ms.is_finite() {
        let next_ms = match plc_comp.params.get("scan_ms") {
            Some(Value::Num(cur)) if *cur > 0.0 => cur.min(profile.scan_ms),
            _ => profile.scan_ms,
        };
        plc_comp.params.insert("scan_ms".into(), Value::Num(next_ms));
    }
}

fn normalize_prefix(prefix: &str) -> String {
    let p = prefix.trim();
    if p.is_empty() {
        String::new()
    } else if p.ends_with('_') || p.ends_with('.') || p.ends_with(':') || p.ends_with('/') {
        p.to_string()
    } else {
        format!("{p}_")
    }
}

/// Parse the `io_map` JSON attribute of a `ctl_plc` component.
pub fn parse_io_map_param(comp: &Component) -> Result<Vec<IoBinding>, String> {
    let raw = match comp.params.get("io_map") {
        Some(Value::Text(s)) => s.trim(),
        _ => return Ok(Vec::new()),
    };
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str(raw).map_err(|e| format!("invalid io_map JSON: {e}"))
}

/// Parse the `faults` JSON attribute of a `ctl_plc` component.
pub fn parse_faults_param(comp: &Component) -> Result<Vec<FaultSpec>, String> {
    let raw = match comp.params.get("faults") {
        Some(Value::Text(s)) => s.trim(),
        _ => return Ok(Vec::new()),
    };
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str(raw).map_err(|e| format!("invalid faults JSON: {e}"))
}

/// Compile a `ctl_plc` program according to its `lang` choice string.
pub fn compile_program_for_lang(lang: &str, program: &str) -> Result<ProgramIr, String> {
    let l = lang.trim().to_ascii_lowercase();
    if l.contains("ladder") || l == "ld" {
        compile_ladder(program)
    } else if l.contains("sfc") || l.contains("sequential") {
        compile_sfc(program)
    } else if l.contains("modbus") || l.contains("sil") {
        Ok(ProgramIr { name: "ModbusSIL".into(), ..ProgramIr::default() })
    } else {
        compile_st(program).map_err(|e| e.to_string())
    }
}

/// Returns `true` if any `ctl_plc` component drives attribute `key` of component `comp` via a `DO`/`AO` binding.
pub fn drives(project: &Project, comp: &str, key: &str) -> bool {
    project.components.iter().filter(|c| c.kind == "ctl_plc").any(|c| {
        parse_io_map_param(c).is_ok_and(|list| {
            list.iter()
                .any(|b| b.dir.is_output() && b.target_component.trim() == comp && b.target_channel.trim() == key)
        })
    })
}

/// Model-check validation for all `ctl_plc` components (`validate.rs` hook).
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| c.kind == "ctl_plc") {
        let lang = match c.params.get("lang") {
            Some(Value::Choice(s)) => s.clone(),
            _ => PLC_LANGS[0].to_string(),
        };
        let prog = match c.params.get("program") {
            Some(Value::Text(s)) => s.clone(),
            _ => String::new(),
        };
        let is_sil = lang.to_ascii_lowercase().contains("modbus") || lang.to_ascii_lowercase().contains("sil");

        if is_sil {
            let host = match c.params.get("sil_host") {
                Some(Value::Text(s)) => s.as_str(),
                _ => "127.0.0.1",
            };
            if let Err(e) = validate_loopback_host(host) {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
            }
        } else if let Err(e) = compile_program_for_lang(&lang, &prog) {
            out.push(Issue {
                error: true,
                comp: Some(c.id),
                conn: None,
                msg: format!("PLC program compile error: {e}"),
            });
        }

        if let Some(Value::Num(ms)) = c.params.get("scan_ms") {
            if !ms.is_finite() || *ms <= 0.0 {
                out.push(Issue {
                    error: true,
                    comp: Some(c.id),
                    conn: None,
                    msg: format!("PLC scan_ms must be > 0 (got {ms})"),
                });
            }
        }

        match parse_io_map_param(c) {
            Err(e) => out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e }),
            Ok(bindings) => {
                for b in &bindings {
                    if b.tag.trim().is_empty() {
                        out.push(Issue {
                            error: true,
                            comp: Some(c.id),
                            conn: None,
                            msg: "PLC io_map entry has empty 'tag'".into(),
                        });
                        continue;
                    }
                    let tc = b.target_component.trim();
                    let ch = b.target_channel.trim();
                    if tc.is_empty() {
                        continue; // standalone tag
                    }
                    let Some(target_comp) = p.components.iter().find(|x| x.name == tc) else {
                        out.push(Issue {
                            error: true,
                            comp: Some(c.id),
                            conn: None,
                            msg: format!("PLC tag '{}': target component '{}' not found", b.tag, tc),
                        });
                        continue;
                    };
                    if b.dir.is_output()
                        && !ch.is_empty()
                        && !TARGETS.iter().any(|(k, attr, _)| *k == target_comp.kind && *attr == ch)
                    {
                        out.push(Issue {
                            error: true,
                            comp: Some(c.id),
                            conn: None,
                            msg: format!(
                                "PLC output tag '{}': attribute '{}' of {} ('{}') is not a drivable control target",
                                b.tag, ch, target_comp.kind, tc
                            ),
                        });
                    }
                }
            }
        }

        if let Err(e) = parse_faults_param(c) {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetDomain {
    Thermal,
    Source,
    Drive,
    Compressor,
    Valve,
    Hyd,
    Gas,
    Chrono,
    Magnetic,
    Tendon,
    None,
}

fn resolve_target_domain(project: &Project, comp_name: &str, key: &str) -> Result<TargetDomain, String> {
    if comp_name.trim().is_empty() || key.trim().is_empty() {
        return Ok(TargetDomain::None);
    }
    let comp = project
        .components
        .iter()
        .find(|x| x.name == comp_name)
        .ok_or_else(|| format!("PLC driven target: no component '{comp_name}'"))?;
    if !TARGETS.iter().any(|(k, a, _)| *k == comp.kind && *a == key) {
        return Err(format!(
            "PLC driven target '{comp_name} | {key}': attribute '{key}' of '{}' cannot be driven",
            comp.kind
        ));
    }
    Ok(match comp.kind.as_str() {
        "th_heat_source" | "th_flow" | "th_temperature" | "th_convection" => TargetDomain::Thermal,
        "ref_compressor" => TargetDomain::Compressor,
        "ref_valve" => TargetDomain::Valve,
        "gas_orifice" | "gas_valve" | "gas_throttle" => TargetDomain::Gas,
        "el_foc" | "el_dc_ctrl" | "el_vhz" => TargetDomain::Drive,
        "mag_mmf" | "mag_winding" => TargetDomain::Magnetic,
        "spatial_tendon" => TargetDomain::Tendon,
        "motor_rot" | "motor_lin" | "motor_speed" | "torque_source" | "applied_torque" => TargetDomain::Chrono,
        k if crate::hyd::is_hyd(k) => TargetDomain::Hyd,
        _ => TargetDomain::Source,
    })
}

fn drive_plc_target(b: &mut Built, dom: TargetDomain, fid: i32, comp: &str, key: &str, u: f64) -> bool {
    match dom {
        TargetDomain::None => true,
        TargetDomain::Thermal => b.thermal_mut().is_some_and(|th| th.set_input(comp, key, u)),
        TargetDomain::Source => b.circuit_mut().is_some_and(|rt| rt.set_source(comp, u)),
        TargetDomain::Drive => b.circuit_mut().is_some_and(|rt| rt.set_reference(comp, u)),
        TargetDomain::Compressor => b.refrig_mut().is_some_and(|r| r.set_speed(comp, u)),
        TargetDomain::Valve => b.refrig_mut().is_some_and(|r| r.set_opening(comp, u)),
        TargetDomain::Hyd => b.hyd_mut().is_some_and(|h| h.set_input(comp, key, u)),
        TargetDomain::Gas => b.gas_mut().is_some_and(|g| g.net.set_input(comp, key, u)),
        TargetDomain::Magnetic => b.mag_mut().is_some_and(|m| m.set_input(comp, key, u)),
        TargetDomain::Tendon => b.tendon_mut().is_some_and(|td| td.set_input(comp, key, u)),
        TargetDomain::Chrono => {
            if fid >= 0 {
                b.sim.function_set_const(fid, u);
            }
            true
        }
    }
}

fn find_channel_idx(b: &Built, comp: &str, ch_name: &str) -> Option<usize> {
    if let Some(i) = b.channels.iter().position(|x| x.comp == comp && x.name == ch_name) {
        return Some(i);
    }
    let cands: Vec<usize> = b
        .channels
        .iter()
        .enumerate()
        .filter(|(_, x)| x.comp == comp && x.name.contains(ch_name))
        .map(|(i, _)| i)
        .collect();
    (cands.len() == 1).then(|| cands[0])
}

struct InputLink {
    tag: String,
    comp: String,
    ch_name: String,
    resolved_ch: Option<usize>,
    default_val: f64,
}

struct OutputLink {
    tag: String,
    comp: String,
    key: String,
    dom: TargetDomain,
    fid: i32,
}

/// One assembled runtime `ctl_plc` instance managed by [`PlcSystemRt`].
struct PlcInstance {
    comp: String,
    bus: Box<dyn PlcIoBus>,
    scan_period_s: f64,
    next_scan_t: f64,
    prev_scan_t: Option<f64>,
    inputs: Vec<InputLink>,
    outputs: Vec<OutputLink>,
    inputs_resolved: bool,
    /// Core diagnostic channel function handles:
    /// `[safety_ok, active_sfc_step, rung_mask, scan_count, scan_overruns, scan_time_ms]`.
    diag_fns: [i32; 6],
    /// Per-tag `io:<tag>` channel function handles.
    io_fns: Vec<(String, i32)>,
    /// Per-timer `tmr:<inst>.ET` channel function handles.
    timer_fns: Vec<(String, i32)>,
    /// Per-counter `cnt:<inst>.CV` channel function handles.
    counter_fns: Vec<(String, i32)>,
    /// Per-variable `var:<name>` channel function handles for named internal PLC variables.
    var_fns: Vec<(String, i32)>,
    /// Per-SFC-step `sfc:<step_name>` indicator channel function handles `(step_id, fid)`.
    sfc_step_fns: Vec<(i64, i32)>,
    /// Fault window breakpoints [s] so adaptive stepping aligns cleanly with fault edges.
    fault_breakpoints: Vec<f64>,
}

/// Collection of all `ctl_plc` instances in a built model, stepped inside `CtlRt`.
pub struct PlcSystemRt {
    instances: Vec<PlcInstance>,
}

impl PlcSystemRt {
    /// Assemble all `ctl_plc` components of `project` for `case`.
    pub fn build(cx: &mut Ctx, project: &Project, case: usize) -> Result<Option<Self>, String> {
        let mut instances = Vec::new();
        for c in project.components.iter().filter(|c| c.kind == "ctl_plc") {
            let p = P { comp: c, project, case };
            let ctx = |e: String| format!("{}: {e}", c.name);
            let pp = PlcParams::try_read(&p).map_err(ctx)?;
            let lang = pp.lang;
            let prog_src = pp.program;
            let scan_ms = pp.scan_ms.max(1e-3);
            let watchdog_ms = pp.watchdog_ms.max(scan_ms);
            let safety_gate = pp.safety_gate;
            let emit_io = pp.emit_io_channels;
            let bindings = parse_io_map_param(c).map_err(ctx)?;
            let faults = parse_faults_param(c).map_err(ctx)?;

            let mut fault_breakpoints = Vec::new();
            for f in &faults {
                if f.t_start.is_finite() && f.t_start > 0.0 {
                    fault_breakpoints.push(f.t_start);
                }
                if let Some(te) = f.t_end {
                    if te.is_finite() && te > 0.0 {
                        fault_breakpoints.push(te);
                    }
                }
            }

            let is_sil = lang.to_ascii_lowercase().contains("modbus") || lang.to_ascii_lowercase().contains("sil");

            let (bus, timer_names, counter_names, var_names, sfc_steps): (
                Box<dyn PlcIoBus>,
                Vec<String>,
                Vec<String>,
                Vec<(String, f64)>,
                Vec<(i64, String)>,
            ) = if is_sil {
                let host = pp.sil_host;
                let port = pp.sil_port.clamp(1, 65535) as u16;
                let unit_id = pp.sil_unit_id.clamp(0, 255) as u8;
                let sil = LoopbackModbusTcpBus::new(
                    c.name.clone(),
                    &host,
                    port,
                    unit_id,
                    bindings.clone(),
                    faults.clone(),
                    Duration::from_secs(2),
                )
                .map_err(ctx)?;
                (Box::new(sil), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            } else {
                let ir = compile_program_for_lang(&lang, &prog_src).map_err(ctx)?;
                let rt = PlcRuntime::new(
                    ir,
                    bindings.clone(),
                    faults.clone(),
                    scan_ms * 1e-3,
                    watchdog_ms * 1e-3,
                    safety_gate,
                )
                .map_err(ctx)?;
                let t_names: Vec<String> =
                    rt.fbs.iter().filter(|(_, fb)| fb.timer_status().is_some()).map(|(k, _)| k.clone()).collect();
                let c_names: Vec<String> =
                    rt.fbs.iter().filter(|(_, fb)| fb.counter_status().is_some()).map(|(k, _)| k.clone()).collect();
                let io_tags: std::collections::BTreeSet<&str> = bindings.iter().map(|b| b.tag.as_str()).collect();
                let mut v_names: Vec<(String, f64)> = rt
                    .program
                    .var_decls
                    .iter()
                    .filter(|d| !d.name.starts_with("__") && d.name != "safety_ok" && !io_tags.contains(d.name.as_str()))
                    .map(|d| (d.name.clone(), d.initial.as_real()))
                    .collect();
                v_names.sort_by(|a, b| a.0.cmp(&b.0));
                v_names.dedup_by(|a, b| a.0 == b.0);
                let steps: Vec<(i64, String)> =
                    rt.program.sfc_step_names.iter().map(|(&id, name)| (id, name.clone())).collect();
                (Box::new(InProcessPlcBus::new(c.name.clone(), rt)), t_names, c_names, v_names, steps)
            };

            let mut inputs = Vec::new();
            let mut outputs = Vec::new();
            for b in &bindings {
                if b.dir.is_input() {
                    inputs.push(InputLink {
                        tag: b.tag.clone(),
                        comp: b.target_component.trim().to_string(),
                        ch_name: b.target_channel.trim().to_string(),
                        resolved_ch: None,
                        default_val: b.default_val,
                    });
                } else {
                    let dom = resolve_target_domain(project, b.target_component.trim(), b.target_channel.trim())
                        .map_err(ctx)?;
                    let fid = if dom == TargetDomain::Chrono {
                        cx.driven
                            .get(&(b.target_component.trim().to_string(), b.target_channel.trim().to_string()))
                            .copied()
                            .unwrap_or(-1)
                    } else {
                        -1
                    };
                    outputs.push(OutputLink {
                        tag: b.tag.clone(),
                        comp: b.target_component.trim().to_string(),
                        key: b.target_channel.trim().to_string(),
                        dom,
                        fid,
                    });
                }
            }

            // Register standard PLC live-trace channels
            let diag_defs = [
                ("safety_ok", "-", 1.0),
                ("active_sfc_step", "-", -1.0),
                ("rung_mask", "-", 0.0),
                ("scan_count", "-", 0.0),
                ("scan_overruns", "-", 0.0),
                ("scan_time_ms", "ms", 0.0),
            ];
            let mut diag_fns = [0i32; 6];
            for (k, (name, unit, init)) in diag_defs.iter().enumerate() {
                let fid = cx.sim.function(0, &[*init])?;
                cx.ch(&c.name, name, unit, Probe::Func(fid, 1.0));
                diag_fns[k] = fid;
            }

            let mut io_fns = Vec::new();
            let mut timer_fns = Vec::new();
            let mut counter_fns = Vec::new();
            let mut var_fns = Vec::new();
            let mut sfc_step_fns = Vec::new();
            if emit_io {
                for b in &bindings {
                    let fid = cx.sim.function(0, &[b.default_val])?;
                    let unit = if b.unit.trim().is_empty() { "-" } else { b.unit.as_str() };
                    cx.ch(&c.name, &format!("io:{}", b.tag), unit, Probe::Func(fid, 1.0));
                    io_fns.push((b.tag.clone(), fid));
                }
                for tn in timer_names {
                    let fid = cx.sim.function(0, &[0.0])?;
                    cx.ch(&c.name, &format!("tmr:{tn}.ET"), "s", Probe::Func(fid, 1.0));
                    timer_fns.push((tn, fid));
                }
                for cn in counter_names {
                    let fid = cx.sim.function(0, &[0.0])?;
                    cx.ch(&c.name, &format!("cnt:{cn}.CV"), "-", Probe::Func(fid, 1.0));
                    counter_fns.push((cn, fid));
                }
                for (vn, init) in var_names {
                    let fid = cx.sim.function(0, &[init])?;
                    cx.ch(&c.name, &format!("var:{vn}"), "-", Probe::Func(fid, 1.0));
                    var_fns.push((vn, fid));
                }
                for (step_id, step_name) in sfc_steps {
                    let fid = cx.sim.function(0, &[0.0])?;
                    cx.ch(&c.name, &format!("sfc:{step_name}"), "-", Probe::Func(fid, 1.0));
                    sfc_step_fns.push((step_id, fid));
                }
            }

            instances.push(PlcInstance {
                comp: c.name.clone(),
                bus,
                scan_period_s: scan_ms * 1e-3,
                next_scan_t: 0.0,
                prev_scan_t: None,
                inputs,
                outputs,
                inputs_resolved: false,
                diag_fns,
                io_fns,
                timer_fns,
                counter_fns,
                var_fns,
                sfc_step_fns,
                fault_breakpoints,
            });
        }

        if instances.is_empty() { Ok(None) } else { Ok(Some(Self { instances })) }
    }

    /// Reset all PLC instances back to power-up state (`t = 0`).
    pub fn reset_state(&mut self) {
        for inst in &mut self.instances {
            inst.bus.reset();
            inst.next_scan_t = 0.0;
            inst.prev_scan_t = None;
        }
    }

    /// Next scheduled PLC scan instant or fault-window edge strictly in `(t0, t_max)`.
    pub fn next_breakpoint(&self, t0: f64, t_max: f64) -> Option<f64> {
        if !(t_max > t0) {
            return None;
        }
        let eps = 1e-12 * t0.abs().max(1.0);
        let mut best: Option<f64> = None;
        let mut consider = |tb: f64| {
            if tb.is_finite() && tb > t0 + eps && tb < t_max - eps {
                best = Some(best.map_or(tb, |b| b.min(tb)));
            }
        };
        for inst in &self.instances {
            consider(inst.next_scan_t);
            for &fb in &inst.fault_breakpoints {
                consider(fb);
            }
        }
        best
    }

    /// Execute all due PLC scans at simulation time `t` [s], driving bound actuators and updating channels.
    pub fn step(&mut self, b: &mut Built, t: f64) -> Result<(), String> {
        for inst in &mut self.instances {
            if !inst.inputs_resolved {
                for inp in &mut inst.inputs {
                    if !inp.comp.is_empty() && !inp.ch_name.is_empty() {
                        inp.resolved_ch = find_channel_idx(b, &inp.comp, &inp.ch_name);
                    }
                }
                inst.inputs_resolved = true;
            }

            let tol = (1e-9 * t.abs().max(inst.scan_period_s)).min(1e-6 * inst.scan_period_s);
            if t + tol < inst.next_scan_t {
                continue;
            }

            // Sample plant input channels into external input map
            let mut ext_inputs = BTreeMap::new();
            {
                let Built { sim, channels, domains, .. } = b;
                let mut cache = domains.eval_cache(Default::default());
                for inp in &inst.inputs {
                    let val = match inp.resolved_ch {
                        Some(ch_idx) => eval_probe(sim, &mut cache, &channels[ch_idx].probe),
                        None => inp.default_val,
                    };
                    ext_inputs.insert(inp.tag.clone(), val);
                }
            }

            let dt_s = inst.prev_scan_t.map(|tp| (t - tp).max(0.0)).unwrap_or(0.0);
            inst.prev_scan_t = Some(t);

            let out_map = inst.bus.step_scan(t, dt_s, &ext_inputs).map_err(|e| format!("{}: {e}", inst.comp))?;

            // Advance next scan deadline onto the fixed scan_period_s grid
            let mut nx = inst.next_scan_t + inst.scan_period_s;
            while nx <= t + tol {
                nx += inst.scan_period_s;
            }
            inst.next_scan_t = nx;

            // Commit actuator outputs onto target components
            for out_link in &inst.outputs {
                if let Some(&u) = out_map.get(&out_link.tag) {
                    if u.is_finite() && !drive_plc_target(b, out_link.dom, out_link.fid, &out_link.comp, &out_link.key, u)
                    {
                        let hint = match (out_link.dom, out_link.key.as_str()) {
                            (TargetDomain::Valve, _) => {
                                " (an expansion valve opening can only be driven on a thermostatic or high-pressure-control valve of a dynamic refrigerant loop: Transient study, compressor model Dynamic)"
                            }
                            (TargetDomain::Thermal, "h") => {
                                " (a convection between two lumped thermal nodes, or one node and a fluid temperature, can be driven; one on a painted FE surface cannot)"
                            }
                            _ => "",
                        };
                        return Err(format!(
                            "{}: output '{}' drives '{} | {}', which is not part of the model run{hint}",
                            inst.comp, out_link.tag, out_link.comp, out_link.key
                        ));
                    }
                }
            }

            // Update CaseResult diagnostic & I/O channels
            if let Some(tr) = inst.bus.last_trace() {
                let diag_vals = [
                    if tr.safety_ok { 1.0 } else { 0.0 },
                    tr.active_sfc_step as f64,
                    tr.rung_mask as f64,
                    tr.scan_count as f64,
                    tr.overrun_count as f64,
                    tr.exec_ms,
                ];
                for (fid, val) in inst.diag_fns.iter().zip(diag_vals.iter()) {
                    b.sim.function_set_const(*fid, *val);
                }
                for (tag, fid) in &inst.io_fns {
                    if let Some(v) = tr.io_snapshot.get(tag) {
                        b.sim.function_set_const(*fid, v.as_real());
                    }
                }
                for (tn, fid) in &inst.timer_fns {
                    if let Some(&et) = tr.timer_et_s.get(tn) {
                        b.sim.function_set_const(*fid, et);
                    }
                }
                for (cn, fid) in &inst.counter_fns {
                    if let Some(&cv) = tr.counter_cv.get(cn) {
                        b.sim.function_set_const(*fid, cv as f64);
                    }
                }
                for (vn, fid) in &inst.var_fns {
                    if let Some(v) = tr.var_snapshot.get(vn).or_else(|| tr.io_snapshot.get(vn)) {
                        b.sim.function_set_const(*fid, v.as_real());
                    }
                }
                for (step_id, fid) in &inst.sfc_step_fns {
                    b.sim.function_set_const(*fid, if tr.active_sfc_step == *step_id { 1.0 } else { 0.0 });
                }
            } else {
                // Loopback SIL mode: update I/O channels from sent inputs & received outputs
                for (tag, fid) in &inst.io_fns {
                    if let Some(&v) = out_map.get(tag).or_else(|| ext_inputs.get(tag)) {
                        b.sim.function_set_const(*fid, v);
                    }
                }
            }
        }
        Ok(())
    }
}

/// One step of a standalone interlock verification stimulus sequence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InterlockStep {
    /// Duration to hold these inputs [s] (executed in increments of `scan_ms`).
    pub duration_s: f64,
    /// Input tag values applied during this step.
    #[serde(default)]
    pub inputs: BTreeMap<String, f64>,
    /// Expected tag values (or `"safety_ok"` / `"active_sfc_step"`) at the end of this step.
    #[serde(default)]
    pub expect: BTreeMap<String, f64>,
    /// Optional human-readable assertion label.
    #[serde(default)]
    pub label: String,
}

/// Outcome of one checked assertion inside [`InterlockReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InterlockCheck {
    pub step_index: usize,
    pub label: String,
    pub tag: String,
    pub expected: f64,
    pub actual: f64,
    pub meets_criterion: bool,
}

/// Standalone interlock verification report (neutral V&V wording + disclaimer).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InterlockReport {
    pub plc_component: String,
    pub total_scans: u64,
    pub simulated_s: f64,
    pub checks: Vec<InterlockCheck>,
    pub meets_all_criteria: bool,
    pub final_safety_ok: bool,
    pub final_active_sfc_step: i64,
    #[serde(default)]
    pub final_active_sfc_step_name: String,
    pub final_rung_mask: u64,
    pub disclaimer: String,
}

/// Execute a rapid standalone interlock verification sequence directly against a `ctl_plc` component
/// without assembling 3D bodies.
pub fn run_interlock_verification(
    comp: &Component,
    steps: &[InterlockStep],
    extra_faults: &[FaultSpec],
) -> Result<InterlockReport, String> {
    let lang = match comp.params.get("lang") {
        Some(Value::Choice(s)) => s.clone(),
        _ => PLC_LANGS[0].to_string(),
    };
    let prog_src = match comp.params.get("program") {
        Some(Value::Text(s)) => s.clone(),
        _ => String::new(),
    };
    let scan_ms = match comp.params.get("scan_ms") {
        Some(Value::Num(v)) if *v > 0.0 => *v,
        _ => 10.0,
    };
    let watchdog_ms = match comp.params.get("watchdog_ms") {
        Some(Value::Num(v)) if *v > 0.0 => *v,
        _ => 50.0,
    };
    let safety_gate = matches!(comp.params.get("safety_gate"), Some(Value::Bool(true)));
    let bindings = parse_io_map_param(comp)?;
    let mut faults = parse_faults_param(comp)?;
    faults.extend_from_slice(extra_faults);

    let ir = compile_program_for_lang(&lang, &prog_src)?;
    let dt_s = scan_ms * 1e-3;
    let mut rt = PlcRuntime::new(ir, bindings, faults, dt_s, watchdog_ms * 1e-3, safety_gate)?;

    let mut t_s = 0.0f64;
    let mut checks = Vec::new();
    for (s_idx, stp) in steps.iter().enumerate() {
        let n_scans = ((stp.duration_s / dt_s).ceil() as usize).max(1);
        for _ in 0..n_scans {
            t_s += dt_s;
            rt.scan(t_s, dt_s, &stp.inputs);
        }
        let tr = &rt.last_trace;
        for (tag, &expected) in &stp.expect {
            let actual = match tag.as_str() {
                "safety_ok" => {
                    if tr.safety_ok {
                        1.0
                    } else {
                        0.0
                    }
                }
                "active_sfc_step" => tr.active_sfc_step as f64,
                "rung_mask" => tr.rung_mask as f64,
                "scan_overruns" => tr.overrun_count as f64,
                other => tr
                    .io_snapshot
                    .get(other)
                    .or_else(|| rt.vars.get(other))
                    .copied()
                    .map_or(f64::NAN, PlcValue::as_real),
            };
            let ok = actual.is_finite() && (actual - expected).abs() <= 1e-6 * expected.abs().max(1.0);
            checks.push(InterlockCheck {
                step_index: s_idx,
                label: if stp.label.is_empty() { format!("step_{s_idx}") } else { stp.label.clone() },
                tag: tag.clone(),
                expected,
                actual,
                meets_criterion: ok,
            });
        }
    }

    let meets_all = checks.iter().all(|c| c.meets_criterion);
    Ok(InterlockReport {
        plc_component: comp.name.clone(),
        total_scans: rt.scan_count,
        simulated_s: t_s,
        checks,
        meets_all_criteria: meets_all,
        final_safety_ok: rt.last_trace.safety_ok,
        final_active_sfc_step: rt.last_trace.active_sfc_step,
        final_active_sfc_step_name: rt.last_trace.active_sfc_step_name.clone(),
        final_rung_mask: rt.last_trace.rung_mask,
        disclaimer: PLC_VV_DISCLAIMER.into(),
    })
}

/// MCP helper backing `plc_inspect_io`: returns configured I/O bindings, active faults, and
/// latest simulated channel values from `results` for one or all `ctl_plc` components.
pub fn mcp_inspect_io(project: &Project, results: &[CaseResult], comp_name: Option<&str>) -> Result<Json, String> {
    let plcs: Vec<&Component> =
        project.components.iter().filter(|c| c.kind == "ctl_plc" && comp_name.is_none_or(|n| c.name == n)).collect();
    if plcs.is_empty() {
        return Err(match comp_name {
            Some(n) => format!("no ctl_plc component named '{n}'"),
            None => "project contains no ctl_plc components".into(),
        });
    }
    let last_case = results.first();
    let mut out = Vec::new();
    for c in plcs {
        let bindings = parse_io_map_param(c).unwrap_or_default();
        let faults = parse_faults_param(c).unwrap_or_default();
        let lang = match c.params.get("lang") {
            Some(Value::Choice(s)) => s.clone(),
            _ => PLC_LANGS[0].to_string(),
        };
        let scan_ms = match c.params.get("scan_ms") {
            Some(Value::Num(v)) => *v,
            _ => 10.0,
        };
        let mut live_channels = BTreeMap::new();
        let mut live_vars = BTreeMap::new();
        if let Some(res) = last_case {
            for (idx, ch) in res.channels.iter().enumerate() {
                if ch.comp == c.name {
                    if let Some(v) = res.data.get(idx).and_then(|d| d.last()).copied() {
                        if let Some(vn) = ch.name.strip_prefix("var:") {
                            live_vars.insert(vn.to_string(), v);
                        }
                        live_channels.insert(ch.name.clone(), v);
                    }
                }
            }
        }
        let prog_src = match c.params.get("program") {
            Some(Value::Text(s)) => s.as_str(),
            _ => "",
        };
        let sfc_steps: BTreeMap<i64, String> = compile_program_for_lang(&lang, prog_src)
            .map(|ir| ir.sfc_step_names)
            .unwrap_or_default();
        let active_sfc_step = live_channels.get("active_sfc_step").copied().map(|v| v.round() as i64).unwrap_or(-1);
        let active_sfc_step_name = sfc_steps.get(&active_sfc_step).cloned().unwrap_or_default();
        out.push(json!({
            "component": c.name,
            "lang": lang,
            "scan_ms": scan_ms,
            "bindings": bindings,
            "faults": faults,
            "sfc_steps": sfc_steps,
            "active_sfc_step": active_sfc_step,
            "active_sfc_step_name": active_sfc_step_name,
            "final_vars": live_vars,
            "final_channels": live_channels,
        }));
    }
    Ok(json!({ "plcs": out }))
}

/// MCP helper backing `plc_set_program`: compiles and updates a `ctl_plc` component's language,
/// program text, and optional `io_map` / `faults` JSON.
pub fn mcp_set_program(
    project: &mut Project,
    comp_name: &str,
    lang: Option<&str>,
    program: Option<&str>,
    io_map_json: Option<&str>,
    faults_json: Option<&str>,
) -> Result<Json, String> {
    let comp = project
        .components
        .iter_mut()
        .find(|c| c.kind == "ctl_plc" && c.name == comp_name)
        .ok_or_else(|| format!("no ctl_plc component named '{comp_name}'"))?;

    let new_lang: Option<&str> = match lang {
        Some(l) => Some(
            PLC_LANGS
                .iter()
                .find(|x| x.eq_ignore_ascii_case(l) || x.to_ascii_lowercase().contains(&l.to_ascii_lowercase()))
                .copied()
                .ok_or_else(|| format!("unknown PLC lang '{l}'; expected one of {PLC_LANGS:?}"))?,
        ),
        None => None,
    };
    let eff_lang = match new_lang {
        Some(m) => m.to_string(),
        None => match comp.params.get("lang") {
            Some(Value::Choice(s)) => s.clone(),
            _ => PLC_LANGS[0].to_string(),
        },
    };

    let eff_prog = match program {
        Some(src) => src.to_string(),
        None => match comp.params.get("program") {
            Some(Value::Text(s)) => s.clone(),
            _ => String::new(),
        },
    };

    if let Some(io) = io_map_json {
        let _: Vec<IoBinding> = serde_json::from_str(io).map_err(|e| format!("invalid io_map JSON: {e}"))?;
    }
    if let Some(f) = faults_json {
        let _: Vec<FaultSpec> = serde_json::from_str(f).map_err(|e| format!("invalid faults JSON: {e}"))?;
    }

    // Compile before mutating the component so a failed update never persists broken state.
    let ir = compile_program_for_lang(&eff_lang, &eff_prog)?;

    if let Some(m) = new_lang {
        comp.params.insert("lang".into(), Value::Choice(m.to_string()));
    }
    if let Some(src) = program {
        comp.params.insert("program".into(), Value::Text(src.to_string()));
    }
    if let Some(io) = io_map_json {
        comp.params.insert("io_map".into(), Value::Text(io.to_string()));
    }
    if let Some(f) = faults_json {
        comp.params.insert("faults".into(), Value::Text(f.to_string()));
    }
    Ok(json!({
        "component": comp_name,
        "lang": eff_lang,
        "compiled": true,
        "var_count": ir.var_decls.len(),
        "fb_count": ir.fb_decls.len(),
        "rung_count": ir.rung_labels.len(),
        "sfc_step_count": ir.sfc_step_names.len(),
    }))
}

/// MCP helper backing `plc_validate_interlocks`: runs standalone interlock scenarios against `ctl_plc`.
pub fn mcp_validate_interlocks(
    project: &Project,
    comp_name: &str,
    steps_json: &Json,
    faults_json: Option<&Json>,
) -> Result<Json, String> {
    let comp = project
        .components
        .iter()
        .find(|c| c.kind == "ctl_plc" && c.name == comp_name)
        .ok_or_else(|| format!("no ctl_plc component named '{comp_name}'"))?;
    let steps: Vec<InterlockStep> =
        serde_json::from_value(steps_json.clone()).map_err(|e| format!("invalid steps array: {e}"))?;
    let extra_faults: Vec<FaultSpec> = match faults_json {
        Some(v) if !v.is_null() => {
            serde_json::from_value(v.clone()).map_err(|e| format!("invalid faults array: {e}"))?
        }
        _ => Vec::new(),
    };
    let report = run_interlock_verification(comp, &steps, &extra_faults)?;
    serde_json::to_value(report).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_plc(name: &str) -> Component {
        Component {
            id: 1,
            kind: "ctl_plc".into(),
            name: name.into(),
            pos: [0.0, 0.0],
            params: BTreeMap::new(),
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
        }
    }

    #[test]
    fn bind_plc_io_profile_wires_simready_signals_with_prefix() {
        let mut plc = blank_plc("LinePLC");
        let profile = omp_cad::PlcIoProfile {
            plc_ready: true,
            scan_ms: 5.0,
            signals: vec![
                omp_cad::PlcIoSignal {
                    tag: "pe_entry".into(),
                    dir: omp_cad::PlcIoDir::Di,
                    data_type: omp_cad::PlcIoType::Bool,
                    unit: "-".into(),
                    default_val: 0.0,
                    description: "Entry photoeye".into(),
                    target_component: "PhotoEye".into(),
                    target_channel: "detected".into(),
                },
                omp_cad::PlcIoSignal {
                    tag: "belt_speed".into(),
                    dir: omp_cad::PlcIoDir::Ao,
                    data_type: omp_cad::PlcIoType::Real,
                    unit: "rad/s".into(),
                    default_val: 0.0,
                    description: "Belt drive speed".into(),
                    target_component: "DriveMotor".into(),
                    target_channel: "fn".into(),
                },
            ],
            cycle_summary: "100 Hz conveyor zone".into(),
        };

        bind_plc_io_profile(&mut plc, &profile, "zone2");
        let bindings = parse_io_map_param(&plc).unwrap();
        assert_eq!(bindings.len(), 2);
        assert_eq!(bindings[0].tag, "zone2_pe_entry");
        assert_eq!(bindings[0].target_component, "zone2_PhotoEye");
        assert_eq!(bindings[0].dir, IoDir::Di);
        assert_eq!(bindings[1].tag, "zone2_belt_speed");
        assert_eq!(bindings[1].target_component, "zone2_DriveMotor");
        assert_eq!(bindings[1].dir, IoDir::Ao);
        assert_eq!(plc.params.get("scan_ms"), Some(&Value::Num(5.0)));
    }

    #[test]
    fn standalone_safety_interlock_verification_meets_criteria() {
        let mut plc = blank_plc("SafetyPLC");
        plc.params.insert("lang".into(), Value::Choice(PLC_LANGS[0].into()));
        plc.params.insert("scan_ms".into(), Value::Num(10.0));
        plc.params.insert("safety_gate".into(), Value::Bool(true));
        plc.params.insert(
            "program".into(),
            Value::Text(
                r#"
                VAR
                    sr : SafetyRelay;
                END_VAR
                sr(CH1 := estop_ch1, CH2 := estop_ch2, EDM := contactor_edm, RESET := reset_pb, DISCREPANCY_S := 0.2);
                safety_ok := sr.SAFE_OK;
                motor_cmd := start_pb AND sr.SAFE_OK;
                "#
                .into(),
            ),
        );
        let io = vec![
            IoBinding {
                tag: "estop_ch1".into(),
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
                tag: "estop_ch2".into(),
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
                tag: "contactor_edm".into(),
                dir: IoDir::Di,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 1.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "reset_pb".into(),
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
                tag: "start_pb".into(),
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
        plc.params.insert("io_map".into(), Value::Text(serde_json::to_string(&io).unwrap()));

        let steps = vec![
            InterlockStep {
                duration_s: 0.02,
                inputs: BTreeMap::from([
                    ("estop_ch1".into(), 1.0),
                    ("estop_ch2".into(), 1.0),
                    ("contactor_edm".into(), 1.0),
                    ("reset_pb".into(), 1.0),
                    ("start_pb".into(), 1.0),
                ]),
                expect: BTreeMap::from([("safety_ok".into(), 1.0), ("motor_cmd".into(), 1.0)]),
                label: "reset_and_run".into(),
            },
            InterlockStep {
                duration_s: 0.02,
                inputs: BTreeMap::from([
                    ("estop_ch1".into(), 0.0),
                    ("estop_ch2".into(), 1.0),
                    ("contactor_edm".into(), 0.0),
                    ("reset_pb".into(), 0.0),
                    ("start_pb".into(), 1.0),
                ]),
                expect: BTreeMap::from([("safety_ok".into(), 0.0), ("motor_cmd".into(), 0.0)]),
                label: "estop_trip".into(),
            },
        ];

        let rep = run_interlock_verification(&plc, &steps, &[]).unwrap();
        assert!(rep.meets_all_criteria, "checks failed: {:?}", rep.checks);
        assert!(!rep.final_safety_ok);
    }
}

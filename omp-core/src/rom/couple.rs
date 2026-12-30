//! Reduced-order models on the heat and shaft interfaces of a model (`rom_thermal`, `rom_shaft`).
//!
//! A dynamic ROM ([`ReducedSystem`], e.g. from [`super::interface::fit_interface_rom`]) stands in for a
//! physical subsystem and exchanges power with the rest of the model through its interfaces, in
//! admittance causality (see [`super::interface`]):
//!
//! * `rom_thermal`: inputs = temperatures of the heat nodes wired to `heat1 … heatm` [K or °C],
//!   outputs `1 … m` = heat flows from those nodes into the ROM [W]. Every step the ROM's
//!   backward-Euler step is linearized in the end-of-step temperatures, `Q = q₀ + G T`, and handed to
//!   the lumped network as an external coupling with cross admittances (diagonal and off-diagonal
//!   terms of `G` enter the network matrix), so the network solves the ROM implicitly. The ROM state
//!   is then advanced with the temperatures the network found: for a linear ROM the heat the network
//!   lost equals the heat the ROM took up to round-off, at any step size.
//! * `rom_shaft`: input = speed of the shaft wired to `shaft` relative to the housing [rad/s or rpm],
//!   output 1 = load torque that the ROM takes from the shaft [N·m] (power `T·ω` into the ROM). The
//!   linearized step `T = T_p + G (ω − ω̂)` is split like the torque of an electric machine: the part
//!   `G·ω` as an implicit damper between the shaft and its reaction shaft (direct solvers), the rest as
//!   an externally driven torque `−T_p + G·ω̂`, so Chrono's implicit step applies exactly the ROM torque
//!   at the end-of-step speed.
//!
//! Outputs beyond the interface flows are published as monitor channels. The heat taken up (or the
//! work absorbed) is integrated from what the network or the shaft actually delivered, and the
//! difference to the ROM's own output at the end of the step is the 'coupling residual' channel
//! (zero for linear ROMs; the linearization error of one step for quadratic ones).

use super::block::resolve_rom_path;
use super::interface::{Admittance, admittance, passivity, scheme, steady_affine, step_jac};
use super::io::{RomFile, from_bytes, read_gz_json};
use super::linalg::DMat;
use super::opinf::{ReducedSystem, TimeMode};
use crate::assemble::{Ctx, Probe};
use crate::chrono::Sim;
use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, Side, housing_interface, interface};
use crate::issue::Issue;
use crate::model::{Project, StudyKind};
use crate::params::P;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const ROM_THERMAL: &str = "rom_thermal";
pub const ROM_SHAFT: &str = "rom_shaft";
/// Most heat interfaces of a `rom_thermal` component.
pub const ROM_HEAT_INTERFACES: usize = 6;
/// Where the ROM comes from.
pub const SOURCES: &[&str] = &["File", "Embedded in the model"];
/// Initial reduced state.
pub const INITS: &[&str] = &["Steady state at the initial interface values", "Initial state stored in the ROM"];
/// Reaction to a ROM that fails the passivity check.
pub const PASSIVITY: &[&str] = &["Warn", "Error", "Off"];
/// Meaning of the torque output of a shaft ROM.
pub const TORQUE_SENSES: &[&str] = &["Load (resists the rotation)", "Drive (turns the shaft)"];

/// Name of heat interface `k` (0-based) of a `rom_thermal` component.
pub fn heat_interface(k: usize) -> String {
    format!("heat{}", k + 1)
}

pub fn is_rom_thermal(kind: &str) -> bool {
    kind == ROM_THERMAL
}

/// Whether `kind` is a ROM on physical interfaces.
pub fn is_rom_coupled(kind: &str) -> bool {
    kind == ROM_THERMAL || kind == ROM_SHAFT
}

const THERMAL_ROM_WHAT: &str = "Reduced thermal subsystem: inputs the interface temperatures [K or °C], outputs 1 … m the heat flows into it [W] (.omprom; a relative path is looked up in the working folder and in OMP_ROM_DIR)";
const SHAFT_ROM_WHAT: &str = "Reduced shaft load: input the shaft speed [rad/s or rpm], output 1 the load torque [N·m] (.omprom; a relative path is looked up in the working folder and in OMP_ROM_DIR)";
const ROM_SOURCE_HELP: &str = "File: a .omprom written by the ROM tools (omp::rom). Embedded: the ROM's JSON is stored in the model itself (attribute 'Embedded ROM'), so that the model carries it.";
const ROM_DATA_HELP: &str =
    "A reduced dynamical system as written by omp::rom (the JSON of a .omprom file with \"rom\": \"system\").";
const ROM_INIT_HELP: &str = "Steady state: the reduced state in equilibrium with the interface values at the start (linear ROMs; a quadratic ROM starts from its stored state). Stored: the initial state saved with the ROM (the first training sample).";
const ROM_MAX_STEP_HELP: &str = "A continuous-time ROM takes backward-Euler substeps no longer than this within every run step (0: one step per run step, the discretization of the lumped network). A discrete-time ROM always takes round(Δt / its sample time) of its own steps.";
const ROM_PASSIVITY_HELP: &str = "The interface block of the ROM is checked for passivity at the start (Hermitian part of the admittance ≥ 0 on the imaginary axis and on the unit circle of the step map, stable step map). A passive ROM coupled implicitly to a passive network is stable at any step; a non-passive one can create energy. Warn: a model-check warning when the ROM is not passive; Error: the run is refused. An unstable step map (spectral radius above 1 at the run step) is an error in both, because the ROM then grows by itself; Off skips all checks.";
const ROM_HOUSING_AXIS_HELP: &str = "Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground).";

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rom_thermal`.
    pub struct RomThermalParams {
        source: choice("ROM source", "ROM", SOURCES, SOURCES[0])
            .help(ROM_SOURCE_HELP),
        rom: file("ROM file", "ROM", THERMAL_ROM_WHAT, &["omprom", "json"])
            .when("source", &["File"])
            .help(THERMAL_ROM_WHAT),
        rom_data: text("Embedded ROM (JSON)", "ROM", "")
            .when("source", &["Embedded in the model"])
            .help(ROM_DATA_HELP),
        init: choice("Initial state", "ROM", INITS, INITS[0])
            .help(ROM_INIT_HELP),
        max_step: num("Largest internal step", "Numerics", "s", 0.0)
            .help(ROM_MAX_STEP_HELP),
        passivity: choice("Passivity check", "Numerics", PASSIVITY, PASSIVITY[0])
            .help(ROM_PASSIVITY_HELP),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rom_shaft`.
    pub struct RomShaftParams {
        source: choice("ROM source", "ROM", SOURCES, SOURCES[0])
            .help(ROM_SOURCE_HELP),
        rom: file("ROM file", "ROM", SHAFT_ROM_WHAT, &["omprom", "json"])
            .when("source", &["File"])
            .help(SHAFT_ROM_WHAT),
        rom_data: text("Embedded ROM (JSON)", "ROM", "")
            .when("source", &["Embedded in the model"])
            .help(ROM_DATA_HELP),
        init: choice("Initial state", "ROM", INITS, INITS[0])
            .help(ROM_INIT_HELP),
        max_step: num("Largest internal step", "Numerics", "s", 0.0)
            .help(ROM_MAX_STEP_HELP),
        passivity: choice("Passivity check", "Numerics", PASSIVITY, PASSIVITY[0])
            .help(ROM_PASSIVITY_HELP),
        sense: choice("Torque output", "ROM", TORQUE_SENSES, TORQUE_SENSES[0])
            .help("Load: the ROM's torque output resists the rotation (power T·ω flows into the ROM; a passive load has a positive-real speed-to-torque admittance). Drive: the output turns the shaft (the sign is reversed)."),
        housing_axis: vec3("Shaft axis in the housing frame", "Mounting", "-", [0.0, 0.0, 1.0])
            .help(ROM_HOUSING_AXIS_HELP),
    }
}

/// Library entries of the ROM components with physical interfaces.
pub fn defs() -> Vec<CompDef> {
    let sides = [Side::Left, Side::Right, Side::Top, Side::Bottom, Side::Left, Side::Right];
    let heat: Vec<InterfaceDef> =
        (0..ROM_HEAT_INTERFACES).map(|k| interface(&heat_interface(k), Domain::Heat, false, sides[k])).collect();
    vec![
        CompDef {
            kind: ROM_THERMAL,
            name: "Thermal ROM (heat interfaces)",
            dim: Dim::D0,
            cat: Cat::Thermal,
            also: &[],
            icon: "R",
            chrono: "Reduced-order model on heat interfaces: inputs the node temperatures, outputs the heat flows into the model (implicit in the lumped network)",
            description: "A reduced-order model of a heat-conducting subsystem (a wall, a heat sink, a battery module, a cold plate) trained with omp::rom (operator inference, DMD) that takes the temperatures of the heat nodes wired to heat1 … heatm as inputs and returns the heat flows from those nodes into the subsystem. The network solves the ROM implicitly (its step admittance enters the network matrix), so the coupling is stable for a passive ROM at any step and the heat leaving the network equals the heat the ROM takes up. Interfaces heat1 … heatm match the ROM's inputs in order; further ROM outputs become monitor channels. Channels: heat flow k, temperature k, heat absorbed, net heat flow, coupling residual, monitors.",
            interfaces: heat,
            params: RomThermalParams::param_defs(),
        },
        CompDef {
            kind: ROM_SHAFT,
            name: "Shaft ROM (load / drive)",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "R",
            chrono: "Reduced-order model on a ChShaft: input the shaft speed relative to the housing, output the torque (externally driven shaft torque + implicit ChShaftsTorsionSpring damper)",
            description: "A reduced-order model of a rotating load or drive (a driveline with flexible stages, a fluid coupling, a pump or fan with its flow dynamics) trained with omp::rom: its input is the speed of the shaft wired to 'shaft' relative to the housing, its first output the torque it takes from the shaft. The linear part of the step torque acts implicitly as a damper between the shaft and its reaction, the rest explicitly, so Chrono applies the ROM torque at the end-of-step speed. The reaction acts on the body wired to 'housing' (about the shaft axis in the housing frame) or on the ground. Channels: speed, load torque, power, energy absorbed, coupling residual, monitors.",
            interfaces: vec![interface("shaft", Domain::Shaft, false, Side::Left), housing_interface(Side::Bottom)],
            params: RomShaftParams::param_defs(),
        },
    ]
}

/// Per-attribute help overrides for coupled ROM components (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `rom_thermal` and `rom_shaft`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        ROM_THERMAL => Some(
            "A reduced dynamical model (operator inference or DMD, `.omprom`) on up to six heat interfaces. Causality is admittance: the interface temperatures are the ROM inputs, its first outputs are the heat flows into it [W]. Each step is linearized and solved implicitly with the heat network, so the interface heat flows of the ROM and the network agree to round-off. A passivity check (Hermitian part of the transfer function and of the step map) runs when the model is built: a non-passive ROM is a warning (or an error with 'Passivity check' = Error), an unstable step map is always an error unless the check is Off. Train one with `omp-cli rom train --dynamic opinf` or the training helper; see [[rom_shaft|ROM Shaft Load]] and [[ctl_rom|ROM block]].",
        ),
        ROM_SHAFT => Some(
            "A reduced dynamical model on a 1D shaft: input the shaft speed [rad/s or rpm], first output the load torque [N·m] (sense: load or drive). It is coupled through an implicit damper equal to the ROM's step admittance plus an explicit torque, with the reaction on the housing interface. Channels: speed, load torque, power, energy absorbed, coupling residual.",
        ),
        _ => None,
    }
}

/// Input scaling `u_rom = a·u + b` from the unit the ROM expects (temperatures in K or °C, speeds in
/// rad/s or rpm).
fn input_affine(unit: &str, shaft: bool) -> Result<(f64, f64), String> {
    let u = unit.trim();
    if shaft {
        match u {
            "" | "rad/s" | "1/s" => Ok((1.0, 0.0)),
            "rpm" | "1/min" | "r/min" => Ok((30.0 / std::f64::consts::PI, 0.0)),
            _ => Err(format!("ROM input unit '{u}' is not a speed (rad/s or rpm)")),
        }
    } else {
        match u {
            "" | "K" => Ok((1.0, 0.0)),
            "°C" | "degC" | "C" | "℃" => Ok((1.0, -273.15)),
            _ => Err(format!("ROM input unit '{u}' is not a temperature (K or °C)")),
        }
    }
}

fn check_output_unit(unit: &str, shaft: bool) -> Result<(), String> {
    let u = unit.trim();
    let ok = if shaft { matches!(u, "" | "N·m" | "N*m" | "Nm" | "N m" | "N.m") } else { matches!(u, "" | "W") };
    if ok {
        Ok(())
    } else {
        Err(format!("ROM output unit '{u}' is not {}", if shaft { "a torque (N·m)" } else { "a heat flow (W)" }))
    }
}

/// Loads the reduced system of a ROM component (file or embedded JSON).
pub fn load_system(p: &P) -> Result<ReducedSystem, String> {
    let rf = if p.choice("source") == SOURCES[1] {
        let s = p.text("rom_data");
        if s.trim().is_empty() {
            return Err("no embedded ROM: set 'Embedded ROM (JSON)' or use a ROM file".into());
        }
        from_bytes(s.trim().as_bytes())?
    } else {
        let f = p.text("rom");
        if f.trim().is_empty() {
            return Err("no ROM file: set 'ROM file' to a .omprom written by the ROM tools".into());
        }
        read_gz_json(&resolve_rom_path(&f)?)?
    };
    match rf {
        RomFile::System(s) => Ok(s),
        RomFile::Field(_) | RomFile::Pino(_) => Err("the ROM is a field/PINO ROM; a component on physical interfaces needs a reduced dynamical system (operator inference or DMD)".into()),
    }
}

/// Checks the shape and units of a ROM for a component kind; returns the input scaling per input.
fn check_system(sys: &ReducedSystem, kind: &str) -> Result<Vec<(f64, f64)>, String> {
    let shaft = kind == ROM_SHAFT;
    let m = sys.m;
    if shaft && m != 1 {
        return Err(format!("a shaft ROM has one input (the shaft speed); this ROM has {m}"));
    }
    if !shaft && (m == 0 || m > ROM_HEAT_INTERFACES) {
        return Err(format!(
            "a thermal ROM has 1 … {ROM_HEAT_INTERFACES} inputs (interface temperatures); this ROM has {m}"
        ));
    }
    if sys.outputs.c.rows < m || sys.outputs.c.cols != sys.r {
        return Err(format!(
            "the ROM has {} outputs for {m} inputs: its first {m} outputs must be the interface {}",
            sys.outputs.c.rows,
            if shaft { "torque" } else { "heat flows" }
        ));
    }
    if sys.a.rows != sys.r
        || sys.a.cols != sys.r
        || sys.b.rows != sys.r
        || sys.b.cols != m
        || sys.c.len() != sys.r
        || sys.x0.len() != sys.r
    {
        return Err("the ROM's operators do not match its state and input dimensions".into());
    }
    for k in 0..m {
        check_output_unit(sys.outputs.units.get(k).map(|s| s.as_str()).unwrap_or(""), shaft)?;
    }
    (0..m).map(|k| input_affine(sys.input_units.get(k).map(|s| s.as_str()).unwrap_or(""), shaft)).collect()
}

fn ctx_err(name: &str) -> impl Fn(String) -> String + '_ {
    move |e| format!("{name}: {e}")
}

fn ch_name(sys: &ReducedSystem, i: usize) -> (String, String) {
    let n = sys
        .outputs
        .names
        .get(i)
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("output {}", i + 1));
    (n, sys.outputs.units.get(i).cloned().unwrap_or_default())
}

/// A `rom_thermal` component at run time.
struct ThermalRom {
    sys: ReducedSystem,
    max_step: f64,
    x: Vec<f64>,
    /// external couplings of the network, one per input
    ext: Vec<usize>,
    /// `u_rom = a·T + b` per input
    scale: Vec<(f64, f64)>,
    pred: Option<Admittance>,
    /// static study: steady state `x_c + X_u u`
    steady: Option<(Vec<f64>, DMat)>,
    /// heat flows into the ROM [W], interface temperatures [K], monitors
    q: Vec<f64>,
    t: Vec<f64>,
    mon: Vec<f64>,
    energy: f64,
    resid: f64,
    ch0: usize,
}

/// A `rom_shaft` component at run time.
struct ShaftRom {
    sys: ReducedSystem,
    max_step: f64,
    x: Vec<f64>,
    shaft: i32,
    reaction: i32,
    item: i32,
    /// implicit damper [N·m·s/rad] (0: torque fully explicit)
    damp: f64,
    /// +1: output is a load torque, −1: a drive torque
    sign: f64,
    /// `u_rom = a·ω`
    a: f64,
    pred: Option<(Admittance, f64)>,
    /// explicit torque applied over the current step [N·m]
    t_ex: f64,
    speed: f64,
    torque: f64,
    energy: f64,
    resid: f64,
    mon: Vec<f64>,
    ch0: usize,
}

impl ShaftRom {
    /// Speed state of the shaft relative to its reaction: [angle, speed, acceleration].
    fn rel(&self, sim: &mut Sim) -> [f64; 3] {
        let s = sim.shaft_get(self.shaft);
        let r = sim.shaft_get(self.reaction);
        [s[0] - r[0], s[1] - r[1], s[2] - r[2]]
    }
}

/// ROM components on heat and shaft interfaces, stepped with the other solvers.
pub struct RomRt {
    thermal: Vec<ThermalRom>,
    shaft: Vec<ShaftRom>,
    buf: Arc<Mutex<Vec<f64>>>,
    n_ch: usize,
}

/// Builds the ROM components of the model; None when it has none.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<RomRt>, String> {
    let comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| is_rom_coupled(&c.kind)).collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let study = &project.study;
    if !matches!(study.kind, StudyKind::Transient | StudyKind::Static) {
        return Err("ROM components on heat and shaft interfaces run in Transient and Static studies".into());
    }
    let dt = if study.dt > 0.0 { study.dt } else { 1e-3 };
    let buf = Arc::new(Mutex::new(vec![]));
    let mut rt = RomRt { thermal: vec![], shaft: vec![], buf: buf.clone(), n_ch: 0 };
    let mut chans: Vec<(String, String, String)> = vec![];
    // the damper part of a shaft ROM is implicit with the direct solvers only (the iterative ones apply spring-damper torques explicitly)
    let implicit = study.kind == StudyKind::Transient && !(2..=4).contains(&study.effective_solver().code());
    for c in comps {
        let p = P { comp: c, project, case };
        let e = ctx_err(&c.name);
        let sys = load_system(&p).map_err(&e)?;
        let scale = check_system(&sys, &c.kind).map_err(&e)?;
        if c.kind == ROM_THERMAL {
            let rp = RomThermalParams::try_read(&p).map_err(&e)?;
            let max_step = rp.max_step.max(0.0);
            let sc = scheme(&sys, dt, max_step);
            if let TimeMode::Discrete { dt: ds } = sys.mode
                && ds > 0.0
                && ((dt / ds) - (dt / ds).round()).abs() > 1e-6 * (dt / ds)
            {
                cx.log.push(format!("{}: the run step {dt} s is not a multiple of the ROM's sample time {ds} s: it takes {} of its steps per run step", c.name, sc.n));
            }
            let want_steady = rp.init == INITS[0];
            let pas = rp.passivity;
            let th = thermal.as_mut().ok_or_else(|| e("the heat interfaces are not wired to a heat node".into()))?;
            let m = sys.m;
            let mut ext = vec![];
            for k in 0..m {
                let name = heat_interface(k);
                match th.ext_attach(c.id, &name).map_err(&e)? {
                    Some(i) => ext.push(i),
                    None => {
                        return Err(e(format!(
                            "interface {name} is not wired: the ROM has {m} temperature inputs, wire heat1 … heat{m} to heat nodes"
                        )));
                    }
                }
            }
            let t0: Vec<f64> = ext.iter().map(|&i| th.ext_temp(i)).collect();
            let u0: Vec<f64> = t0.iter().zip(&scale).map(|(t, (a, b))| a * t + b).collect();
            let mut x = sys.x0.clone();
            if want_steady {
                match steady_affine(&sys) {
                    Ok((xc, xu)) => {
                        x = xc;
                        xu.matvec_add(&u0, &mut x);
                    }
                    Err(msg) => cx.log.push(format!("{}: {msg}; it starts from its stored state", c.name)),
                }
            }
            if pas != PASSIVITY[2] {
                let r = passivity(&sys, &x, &u0, sc, 1.0).map_err(&e)?;
                let line = format!("{}: passivity of the heat interfaces: {}", c.name, r.summary());
                if !r.stable() && study.kind == StudyKind::Transient {
                    return Err(format!(
                        "{line}: the step map of the ROM is unstable at the run step (spectral radius {:.6} > 1), so the run would diverge (backward Euler is A-stable: the reduced operator itself has growing modes); retrain it (more regularization, lower rank) or set 'Passivity check' to Off",
                        r.step_radius
                    ));
                }
                if !r.passive() && pas == PASSIVITY[1] {
                    return Err(format!(
                        "{line}: the ROM is not passive (it can create heat); retrain it (more regularization, lower rank) or set 'Passivity check' to Warn"
                    ));
                }
                cx.log.push(if r.passive() {
                    line
                } else {
                    format!("{line} - NOT passive: the coupled run may gain energy")
                });
            }
            let y = sys.output(&x, &u0);
            let ch0 = chans.len();
            for k in 0..m {
                chans.push((c.name.clone(), format!("heat flow {}", k + 1), "W".into()));
                chans.push((c.name.clone(), format!("temperature {}", k + 1), "K".into()));
            }
            chans.push((c.name.clone(), "heat absorbed".into(), "J".into()));
            chans.push((c.name.clone(), "net heat flow".into(), "W".into()));
            chans.push((c.name.clone(), "coupling residual".into(), "W".into()));
            for i in m..sys.outputs.c.rows {
                let (n, u) = ch_name(&sys, i);
                chans.push((c.name.clone(), n, u));
            }
            cx.log.push(format!(
                "{}: thermal ROM, {} states, {} heat interfaces, {} monitor outputs{}",
                c.name,
                sys.r,
                m,
                sys.outputs.c.rows - m,
                if sys.is_quadratic() { ", quadratic" } else { "" }
            ));
            rt.thermal.push(ThermalRom {
                q: y[..m].to_vec(),
                mon: y[m..].to_vec(),
                t: t0,
                sys,
                max_step,
                x,
                ext,
                scale,
                pred: None,
                steady: None,
                energy: 0.0,
                resid: 0.0,
                ch0,
            });
        } else {
            let rp = RomShaftParams::try_read(&p).map_err(&e)?;
            let max_step = rp.max_step.max(0.0);
            let sc = scheme(&sys, dt, max_step);
            if let TimeMode::Discrete { dt: ds } = sys.mode
                && ds > 0.0
                && ((dt / ds) - (dt / ds).round()).abs() > 1e-6 * (dt / ds)
            {
                cx.log.push(format!("{}: the run step {dt} s is not a multiple of the ROM's sample time {ds} s: it takes {} of its steps per run step", c.name, sc.n));
            }
            let want_steady = rp.init == INITS[0];
            let pas = rp.passivity;
            let sid = match shaft_interfaces.get(&(c.id, "shaft".to_string())) {
                Some(&s) => s,
                None => return Err(e("the 'shaft' interface is not wired to a shaft".into())),
            };
            let gs = cx.ground_shaft().map_err(&e)?;
            if sid == gs {
                return Err(e("the 'shaft' interface is wired to the ground only: wire it to a shaft".into()));
            }
            let reaction = cx.reaction_shaft(c.id, "housing", rp.housing_axis).map_err(&e)?;
            let item = cx.sim.shaft_couple_add(12, sid, reaction, -1, &[], -1, -1).map_err(&e)?;
            let sign = if rp.sense == TORQUE_SENSES[1] { -1.0 } else { 1.0 };
            let a = scale[0].0;
            let s0 = cx.sim.shaft_get(sid);
            let r0 = cx.sim.shaft_get(reaction);
            let w0 = s0[1] - r0[1];
            let u0 = vec![a * w0];
            let mut x = sys.x0.clone();
            if want_steady {
                match steady_affine(&sys) {
                    Ok((xc, xu)) => {
                        x = xc;
                        xu.matvec_add(&u0, &mut x);
                    }
                    Err(msg) => cx.log.push(format!("{}: {msg}; it starts from its stored state", c.name)),
                }
            }
            if pas != PASSIVITY[2] {
                let r = passivity(&sys, &x, &u0, sc, sign).map_err(&e)?;
                let line = format!("{}: passivity of the shaft interface: {}", c.name, r.summary());
                if !r.stable() && study.kind == StudyKind::Transient {
                    return Err(format!(
                        "{line}: the step map of the ROM is unstable at the run step (spectral radius {:.6} > 1), so the run would diverge (backward Euler is A-stable: the reduced operator itself has growing modes); retrain it (more regularization, lower rank) or set 'Passivity check' to Off",
                        r.step_radius
                    ));
                }
                if !r.passive() && pas == PASSIVITY[1] {
                    return Err(format!(
                        "{line}: the ROM is not passive (it can drive the shaft from nothing); retrain it or set 'Passivity check' to Warn"
                    ));
                }
                cx.log.push(if r.passive() {
                    line
                } else {
                    format!("{line} - NOT passive: the coupled run may gain energy")
                });
            }
            // implicit part: the step admittance dT/dω at the start (constant for a linear ROM at a fixed step)
            let adm = admittance(&sys, &x, &u0, sc).map_err(&e)?;
            let g = sign * adm.g.at(0, 0) * a;
            let damp = if implicit && g > 0.0 { g } else { 0.0 };
            if damp > 0.0 {
                cx.sim.shaft_couple_add(0, sid, reaction, -1, &[0.0, damp, 0.0], -1, -1).map_err(&e)?;
            } else if study.kind == StudyKind::Transient && g > 0.0 {
                cx.log.push(format!("{}: the ROM torque is applied explicitly with this solver (stable for Δt < J/{g:.4e}, J the inertia on the shaft)", c.name));
            }
            let y = sys.output(&x, &u0);
            let ch0 = chans.len();
            for (n, u) in [
                ("speed", "rad/s"),
                ("load torque", "N·m"),
                ("power", "W"),
                ("energy absorbed", "J"),
                ("coupling residual", "N·m"),
            ] {
                chans.push((c.name.clone(), n.into(), u.into()));
            }
            for i in 1..sys.outputs.c.rows {
                let (n, u) = ch_name(&sys, i);
                chans.push((c.name.clone(), n, u));
            }
            cx.log.push(format!(
                "{}: shaft ROM, {} states, implicit damping {damp:.4e} N·m·s/rad{}",
                c.name,
                sys.r,
                if sys.is_quadratic() { ", quadratic" } else { "" }
            ));
            rt.shaft.push(ShaftRom {
                torque: sign * y[0],
                mon: y[1..].to_vec(),
                sys,
                max_step,
                x,
                shaft: sid,
                reaction,
                item,
                damp,
                sign,
                a,
                pred: None,
                t_ex: 0.0,
                speed: w0,
                energy: 0.0,
                resid: 0.0,
                ch0,
            });
        }
    }
    rt.n_ch = chans.len();
    rt.publish();
    for (i, (c, n, u)) in chans.iter().enumerate() {
        cx.ch(c, n, u, Probe::Vt(buf.clone(), i));
    }
    Ok(Some(rt))
}

impl RomRt {
    pub fn has_thermal(&self) -> bool {
        !self.thermal.is_empty()
    }

    pub fn has_shaft(&self) -> bool {
        !self.shaft.is_empty()
    }

    /// Writes the channel values.
    fn publish(&self) {
        let mut v = vec![0.0; self.n_ch];
        for r in &self.thermal {
            let m = r.ext.len();
            let mut i = r.ch0;
            for k in 0..m {
                v[i] = r.q[k];
                v[i + 1] = r.t[k];
                i += 2;
            }
            v[i] = r.energy;
            v[i + 1] = r.q.iter().sum();
            v[i + 2] = r.resid;
            i += 3;
            for y in &r.mon {
                v[i] = *y;
                i += 1;
            }
        }
        for r in &self.shaft {
            let i = r.ch0;
            v[i] = r.speed;
            v[i + 1] = r.torque;
            v[i + 2] = r.torque * r.speed;
            v[i + 3] = r.energy;
            v[i + 4] = r.resid;
            for (k, y) in r.mon.iter().enumerate() {
                v[i + 5 + k] = *y;
            }
        }
        if let Ok(mut b) = self.buf.lock() {
            *b = v;
        }
    }

    /// Before the step of the network and of Chrono: the linearized step of every ROM is handed to the
    /// network (heat interfaces: `Q = q₀ + G T`, implicit) and to the shafts (explicit torque + damper).
    pub fn before(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        dt: f64,
    ) -> Result<(), String> {
        for r in self.thermal.iter_mut() {
            let th = thermal.as_deref_mut().ok_or("thermal ROM without a heat network")?;
            let u: Vec<f64> = r.ext.iter().zip(&r.scale).map(|(&e, (a, b))| a * th.ext_temp(e) + b).collect();
            let adm = admittance(&r.sys, &r.x, &u, scheme(&r.sys, dt, r.max_step))?;
            let m = r.ext.len();
            for k in 0..m {
                // Q_k = y_p,k + Σ_j G_kj (a_j T_j + b_j − u_p,j)
                let mut q0 = adm.y_pred[k];
                let mut cross = Vec::with_capacity(m);
                for j in 0..m {
                    let g = adm.g.at(k, j);
                    q0 += g * (r.scale[j].1 - u[j]);
                    cross.push((r.ext[j], g * r.scale[j].0));
                }
                th.ext_set(r.ext[k], 0.0, 293.15, q0);
                th.ext_set_cross(r.ext[k], &cross);
            }
            r.pred = Some(adm);
        }
        for r in self.shaft.iter_mut() {
            let s = r.rel(sim);
            // speed extrapolated to the end of the step: the linearization point of a quadratic ROM
            let w_hat = s[1] + dt * s[2];
            let adm = admittance(&r.sys, &r.x, &[r.a * w_hat], scheme(&r.sys, dt, r.max_step))?;
            // load torque T_L(ω) = sign·(y_p + G a (ω − ω̂)); on the shaft −T_L = −sign·y_p + c ω̂ − c ω (damper) for c = sign·G·a
            r.t_ex = -r.sign * adm.y_pred[0] + r.damp * w_hat;
            sim.shaft_torque_set(r.item, r.t_ex);
            r.pred = Some((adm, w_hat));
        }
        Ok(())
    }

    /// After the step: every ROM advances with the end-of-step interface values the solvers found.
    pub fn after(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        dt: f64,
    ) -> Result<(), String> {
        for r in self.thermal.iter_mut() {
            let th = thermal.ok_or("thermal ROM without a heat network")?;
            let Some(adm) = r.pred.take() else { continue };
            let t: Vec<f64> = r.ext.iter().map(|&e| th.ext_temp(e)).collect();
            let u: Vec<f64> = t.iter().zip(&r.scale).map(|(t, (a, b))| a * t + b).collect();
            let x1 = if r.sys.is_quadratic() {
                step_jac(&r.sys, &r.x, &u, scheme(&r.sys, dt, r.max_step))?.x1
            } else {
                adm.state_at(&u)
            };
            let y = r.sys.output(&x1, &u);
            let m = r.ext.len();
            let q_net: Vec<f64> = r.ext.iter().map(|&e| th.ext_heat(e)).collect();
            r.energy += q_net.iter().sum::<f64>() * dt;
            r.resid = (0..m).map(|k| (y[k] - q_net[k]).abs()).fold(0.0, f64::max);
            r.q = q_net;
            r.mon = y[m..].to_vec();
            r.t = t;
            r.x = x1;
        }
        for r in self.shaft.iter_mut() {
            let Some((adm, _)) = r.pred.take() else { continue };
            let w = r.rel(sim)[1];
            let u = [r.a * w];
            let x1 = if r.sys.is_quadratic() {
                step_jac(&r.sys, &r.x, &u, scheme(&r.sys, dt, r.max_step))?.x1
            } else {
                adm.state_at(&u)
            };
            let y = r.sys.output(&x1, &u);
            let t_rom = r.sign * y[0];
            // torque Chrono applied to the shaft over the step: explicit part and the damper at the end-of-step speed
            let applied = r.t_ex - r.damp * w;
            r.resid = applied + t_rom;
            r.torque = -applied;
            r.speed = w;
            r.energy += r.torque * w * dt;
            r.mon = y[1..].to_vec();
            r.x = x1;
        }
        self.publish();
        Ok(())
    }

    /// Static study: the steady admittance of every ROM is handed to the network (heat interfaces) and the
    /// steady torque at rest to the shafts, before the steady solves.
    pub fn prepare_static(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
    ) -> Result<(), String> {
        for r in self.thermal.iter_mut() {
            let th = thermal.as_deref_mut().ok_or("thermal ROM without a heat network")?;
            let (xc, xu) = steady_affine(&r.sys)?;
            let m = r.ext.len();
            // y = y₀ + C (x_c + X_u u) + D u = q_s + G_s u
            let zero = vec![0.0; m];
            let qs = r.sys.output(&xc, &zero);
            let gs = super::interface::output_gain(&r.sys, &xu);
            for k in 0..m {
                let mut q0 = qs[k];
                let mut cross = Vec::with_capacity(m);
                for j in 0..m {
                    q0 += gs.at(k, j) * r.scale[j].1;
                    cross.push((r.ext[j], gs.at(k, j) * r.scale[j].0));
                }
                th.ext_set(r.ext[k], 0.0, 293.15, q0);
                th.ext_set_cross(r.ext[k], &cross);
            }
            r.steady = Some((xc, xu));
        }
        for r in self.shaft.iter_mut() {
            let (xc, _) = steady_affine(&r.sys)?;
            let y = r.sys.output(&xc, &[0.0]);
            r.t_ex = -r.sign * y[0];
            sim.shaft_torque_set(r.item, r.t_ex);
            r.x = xc;
        }
        Ok(())
    }

    /// Static study: reduced states and channels at the steady interface values.
    pub fn finish_static(&mut self, sim: &mut Sim, thermal: Option<&crate::thermal_net::Runtime>) {
        for r in self.thermal.iter_mut() {
            let (Some(th), Some((xc, xu))) = (thermal, r.steady.as_ref()) else { continue };
            let t: Vec<f64> = r.ext.iter().map(|&e| th.ext_temp(e)).collect();
            let u: Vec<f64> = t.iter().zip(&r.scale).map(|(t, (a, b))| a * t + b).collect();
            let mut x = xc.clone();
            xu.matvec_add(&u, &mut x);
            let y = r.sys.output(&x, &u);
            let m = r.ext.len();
            let q_net: Vec<f64> = r.ext.iter().map(|&e| th.ext_heat(e)).collect();
            r.resid = (0..m).map(|k| (y[k] - q_net[k]).abs()).fold(0.0, f64::max);
            r.q = y[..m].to_vec();
            r.mon = y[m..].to_vec();
            r.t = t;
            r.x = x;
        }
        for r in self.shaft.iter_mut() {
            let y = r.sys.output(&r.x, &[0.0]);
            r.speed = r.rel(sim)[1];
            r.torque = r.sign * y[0];
            r.mon = y[1..].to_vec();
        }
        self.publish();
    }
}

/// Whether interface `name` of component `id` is wired.
fn wired(p: &Project, id: u32, name: &str) -> bool {
    p.connections.iter().any(|x| (x.a.comp == id && x.a.interface == name) || (x.b.comp == id && x.b.interface == name))
}

/// Model checks of the ROM components on heat and shaft interfaces.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_rom_coupled(&c.kind)) {
        let mut push = |error: bool, msg: String| out.push(Issue { error, comp: Some(c.id), conn: None, msg });
        if !matches!(p.study.kind, StudyKind::Transient | StudyKind::Static) {
            push(true, "a ROM on physical interfaces runs in Transient and Static studies only".into());
            continue;
        }
        let pp = P { comp: c, project: p, case: 0 };
        let sys = match load_system(&pp) {
            Ok(s) => s,
            Err(e) => {
                push(true, e);
                continue;
            }
        };
        let scale = match check_system(&sys, &c.kind) {
            Ok(s) => s,
            Err(e) => {
                push(true, e);
                continue;
            }
        };
        if p.study.kind == StudyKind::Static
            && let Err(e) = steady_affine(&sys)
        {
            push(true, e);
        }
        let shaft = c.kind == ROM_SHAFT;
        if shaft {
            if !wired(p, c.id, "shaft") {
                push(
                    true,
                    "the 'shaft' interface is not wired: wire it to a shaft (a Shaft, a motor or gearbox shaft)".into(),
                );
            }
        } else {
            for k in 0..ROM_HEAT_INTERFACES {
                let name = heat_interface(k);
                match (k < sys.m, wired(p, c.id, &name)) {
                    (true, false) => push(
                        true,
                        format!(
                            "interface {name} is not wired: the ROM has {} temperature inputs (heat1 … heat{})",
                            sys.m, sys.m
                        ),
                    ),
                    (false, true) => push(
                        false,
                        format!("interface {name} is wired but the ROM has only {} inputs: it is not used", sys.m),
                    ),
                    _ => {}
                }
            }
        }
        let pas = pp.choice("passivity");
        if pas != PASSIVITY[2] && p.study.kind == StudyKind::Transient {
            let dt = if p.study.dt > 0.0 { p.study.dt } else { 1e-3 };
            let max_step = pp.num("max_step").unwrap_or(0.0).max(0.0);
            let sign = if shaft && pp.choice("sense") == TORQUE_SENSES[1] { -1.0 } else { 1.0 };
            let u: Vec<f64> = scale.iter().map(|(_, b)| if shaft { 0.0 } else { 293.15 + b }).collect();
            match passivity(&sys, &sys.x0, &u, scheme(&sys, dt, max_step), sign) {
                Ok(r) if !r.stable() => push(
                    true,
                    format!(
                        "the step map of the ROM is unstable at the run step (spectral radius {:.6} > 1): the run would diverge; retrain it (more regularization, lower rank) or set 'Passivity check' to Off ({})",
                        r.step_radius,
                        r.summary()
                    ),
                ),
                Ok(r) if !r.passive() => push(
                    pas == PASSIVITY[1],
                    format!(
                        "the ROM is not passive at the run step ({}): coupled to the model it can create energy",
                        r.summary()
                    ),
                ),
                Ok(_) => {}
                Err(e) => push(false, format!("passivity check failed: {e}")),
            }
        }
    }
}

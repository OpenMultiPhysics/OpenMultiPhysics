//! Interactive real-time physics simulation ("video game mode").
//!
//! Provides:
//! * [`assess_realtime`] — static complexity assessment that classifies whether a model is
//!   expected to sustain real-time stepping (`RtRisk::Low`, `Moderate`, `High`, or `Unsupported`).
//! * [`spawn_realtime`] — spawns a wall-clock-paced background simulation worker that streams
//!   60 Hz [`RtFrame`] snapshots, channel samples, and vehicle telemetry to the GUI while
//!   applying live [`RtCmd`] inputs (vehicle throttle/steering/braking/drive mode, motor/actuator
//!   overrides, pause/speed/reset/stop).

use crate::assemble::{self, Built, P, Visual};
use crate::model::{Integrator, LinearSolver, Project, StudyKind};
use crate::run::{CaseResult, ChannelMeta, Snapshot};
use crate::vehicle::VehicleViz;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

/// Risk level for sustaining real-time interactive simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RtRisk {
    Low,
    Moderate,
    High,
    Unsupported,
}

/// A single complexity or compatibility finding produced by [`assess_realtime`].
#[derive(Clone, Debug)]
pub struct RtWarning {
    pub level: RtRisk,
    pub title: String,
    pub detail: String,
}

/// Result of assessing whether a project can run interactively in real time.
#[derive(Clone, Debug)]
pub struct RtAssessment {
    pub risk: RtRisk,
    pub warnings: Vec<RtWarning>,
    pub summary: String,
    pub dt: f64,
    pub has_vehicles: bool,
    pub has_controls: bool,
}

/// A vehicle registered for interactive real-time driving.
#[derive(Clone, Debug)]
pub struct LiveVehicle {
    pub index: usize,
    pub vehicle_id: i32,
    pub comp_id: u32,
    pub comp_name: String,
    pub has_driver: bool,
    pub is_tracked: bool,
}

/// Underlying solver target driven by a [`LiveControl`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlTarget {
    /// Chrono `OmpLiveFunction` id (`omp_function_set_override`).
    ChronoFn(i32),
    /// Circuit drive or converter controller (`el_foc`, `el_dc_ctrl`, `el_vhz`, `el_afe_ctrl`, `el_dab_ctrl`).
    CircuitCtrl { comp: String, field: String },
    /// Circuit voltage or current source (`el_vsource`, `el_isource`).
    CircuitSource { comp: String },
    /// Circuit PWM source duty ratio (`el_pwm`).
    CircuitPwmDuty { comp: String },
    /// Circuit open-loop converter (`el_half_bridge`, `el_hbridge`, `el_inverter3`).
    CircuitConv { comp: String, field: String },
    /// Standalone electric machine load torque/force or PV irradiance (`el_pmsm`, `el_induction`, `el_dc_motor`, `el_voice_coil`, `el_pv`).
    CircuitLoad { comp: String },
    /// PID controller setpoint (`ctl_pid`).
    PidSetpoint { comp: String },
    /// Gas network element (`gas_ecu`, `gas_throttle`, `gas_valve`, `gas_orifice`, `gas_injector`, `gas_source`).
    Gas { comp: String, key: String },
    /// Lumped thermal network element (`th_heat_source`, `th_flow`, `th_temperature`, `th_convection`).
    Thermal { comp: String, key: String },
    /// Refrigerant loop element (`ref_compressor`, `ref_valve`, `ref_evaporator`, `ref_condenser`).
    Refrig { comp: String, key: String },
    /// Valvetrain speed-function drive (`vt_cam`, `vt_actuator`).
    Valvetrain { comp: String },
    /// CFD domain / rotor / inlet (`cfd_domain`, `cfd_rotor`, `cfd_inlet`).
    Cfd { comp: String, key: String },
}

/// An actuator, motor, drive controller, source, load, brake, clutch, PID setpoint, or coupled domain input registered for live override.
#[derive(Clone, Debug)]
pub struct LiveControl {
    pub id: usize,
    pub comp_id: u32,
    pub comp_name: String,
    pub comp_kind: String,
    pub label: String,
    pub unit: String,
    pub min: f64,
    pub max: f64,
    pub initial: f64,
    pub target: ControlTarget,
    pub is_position: bool,
}

/// Per-frame live telemetry for a vehicle HUD.
#[derive(Clone, Debug, Default)]
pub struct VehicleTelemetry {
    pub comp_name: String,
    pub speed_mps: f64,
    pub engine_rpm: f64,
    pub gear: i32,
    pub throttle: f64,
    pub steering: f64,
    pub braking: f64,
    pub engine_torque: f64,
    pub a_long: f64,
    pub a_lat: f64,
}

/// Initial scene and metadata sent once the interactive system is assembled and initialized.
#[derive(Clone, Debug)]
pub struct RtInit {
    pub visuals: Vec<Visual>,
    /// `(comp_name, channel_name, unit)` for every output channel.
    pub channels: Vec<(String, String, String)>,
    pub size: f64,
    pub dt: f64,
    pub body_count: usize,
    pub dof_count: usize,
    pub vehicles: Vec<LiveVehicle>,
    pub controls: Vec<LiveControl>,
    pub vehicle_viz: Vec<VehicleViz>,
}

/// One real-time visual + telemetry frame streamed from the worker to the UI.
#[derive(Clone, Debug)]
pub struct RtFrame {
    pub sim_time: f64,
    pub wall_time: f64,
    /// Achieved simulated seconds per wall-clock second (smoothed).
    pub rtf: f64,
    pub target_speed: f64,
    /// Average wall-clock time per simulation step [ms] (smoothed).
    pub step_ms: f64,
    /// Smoothed visual frame rate [Hz].
    pub fps: f64,
    pub snap: Snapshot,
    pub sample: Vec<f64>,
    pub vehicles: Vec<VehicleTelemetry>,
    pub paused: bool,
    pub slow_warning: bool,
}

/// Commands sent from the UI to the real-time worker thread.
#[derive(Clone, Debug)]
pub enum RtCmd {
    SetVehicle {
        index: usize,
        manual: bool,
        throttle: f64,
        steering: f64,
        braking: f64,
    },
    SetVehicleDriveMode {
        index: usize,
        mode: i32,
    },
    SetControl {
        id: usize,
        manual: bool,
        value: f64,
    },
    SetPaused(bool),
    SetSpeed(f64),
    Reset,
    Stop {
        save_to_results: bool,
    },
}

/// Events streamed from the real-time worker thread back to the UI.
#[derive(Debug)]
pub enum RtEvent {
    Ready(Box<RtInit>),
    Frame(Box<RtFrame>),
    Log(String),
    Error(String),
    Stopped(Option<Box<CaseResult>>),
}

/// Component kinds that expose interactive live controls in real-time mode.
fn is_controllable_kind(kind: &str) -> bool {
    matches!(
        kind,
        // Mechanics, shafts, actuators, loads & FEA BCs
        "motor_rot"
            | "motor_lin"
            | "motor_speed"
            | "motor_angle"
            | "torque_source"
            | "applied_torque"
            | "lin_actuator"
            | "hydraulic_actuator"
            | "force"
            | "joint_brake"
            | "clutch"
            | "brake"
            | "engine"
            | "prescribed_motion"
            | "tsda"
            | "rsda"
            | "trajectory"
            | "pressure"
            | "temperature_bc"
            | "heat_flux_bc"
            | "convection_bc"
            | "radiation_bc"
            | "heat_source"
            // Electrical drives, converters, sources & standalone machines
            | "el_foc"
            | "el_dc_ctrl"
            | "el_vhz"
            | "el_afe_ctrl"
            | "el_dab_ctrl"
            | "el_vsource"
            | "el_isource"
            | "el_pwm"
            | "el_half_bridge"
            | "el_hbridge"
            | "el_inverter3"
            | "el_pmsm"
            | "el_induction"
            | "el_dc_motor"
            | "el_voice_coil"
            | "el_pv"
            // Control blocks
            | "ctl_pid"
            // Gas dynamics & IC engine
            | "gas_ecu"
            | "gas_throttle"
            | "gas_valve"
            | "gas_orifice"
            | "gas_injector"
            | "gas_source"
            // Lumped thermal network
            | "th_heat_source"
            | "th_flow"
            | "th_temperature"
            | "th_convection"
            // Refrigeration
            | "ref_compressor"
            | "ref_valve"
            | "ref_evaporator"
            | "ref_condenser"
            // Valvetrain
            | "vt_cam"
            | "vt_actuator"
            // CFD
            | "cfd_domain"
            | "cfd_rotor"
            | "cfd_inlet"
    )
}

/// Assesses the computational complexity and compatibility of `project` for interactive real-time simulation.
pub fn assess_realtime(project: &Project, case: usize) -> RtAssessment {
    let flat_owned = crate::subassembly::flatten_for_run(project).ok().flatten();
    let proj = flat_owned.as_ref().unwrap_or(project);
    let scope = crate::scope::RunScope::of(proj);
    let dt = proj.study.dt.max(1e-9);

    let mut warnings: Vec<RtWarning> = Vec::new();
    let mut push = |level: RtRisk, title: &str, detail: String| {
        warnings.push(RtWarning {
            level,
            title: title.to_string(),
            detail,
        });
    };

    let has_vehicles = proj.components.iter().any(|c| crate::vehicle::is_vehicle(&c.kind));
    let has_controls = proj.components.iter().any(|c| is_controllable_kind(&c.kind));

    if proj.components.is_empty() {
        push(
            RtRisk::Unsupported,
            "Empty model",
            "Add mechanical or vehicle components before starting real-time mode.".into(),
        );
    } else if crate::chem::has_chem(proj) && !scope.mech {
        push(
            RtRisk::Unsupported,
            "Chemistry-only model",
            "Chemistry studies do not have a mechanical system to step interactively.".into(),
        );
    } else if !scope.mech {
        push(
            RtRisk::Unsupported,
            "No mechanical system",
            "Real-time interactive mode requires a mechanical, multibody, or vehicle system.".into(),
        );
    } else {
        // ---- High-risk features
        if proj.components.iter().any(|c| c.kind == "cfd_domain") {
            push(
                RtRisk::High,
                "FluidX3D CFD domain",
                "Lattice-Boltzmann CFD co-simulation is much slower than real time.".into(),
            );
        }
        if proj.components.iter().any(|c| c.kind == "vehicle_tracked") {
            push(
                RtRisk::High,
                "Tracked vehicle",
                "Track shoes and bilateral/contact constraints are computationally heavy and rarely run at 1.0x real time.".into(),
            );
        }
        let has_deformable_tire = proj.components.iter().any(|c| {
            let p = P { comp: c, project: proj, case };
            if c.kind == "vehicle_wheeled" {
                let t = p.choice("tire");
                t.contains("ANCF") || t.contains("Reissner") || t.contains("FEA")
            } else if c.kind == "veh_tire" {
                let f = p.choice("file").to_ascii_lowercase();
                f.contains("ancf") || f.contains("reissner") || f.contains("fea")
            } else {
                false
            }
        });
        if has_deformable_tire {
            push(
                RtRisk::High,
                "Deformable FEA tires",
                "ANCF/Reissner/FEA tires require fine time steps and expensive nonlinear solves. Use TMeasy or Pacejka tires for real-time driving.".into(),
            );
        }
        let has_scm_terrain = proj.components.iter().any(|c| {
            if c.kind != "vehicle_terrain" {
                return false;
            }
            let ty = P { comp: c, project: proj, case }.choice("type");
            ty.contains("SCM") || ty.to_ascii_lowercase().contains("deformable")
        });
        if has_scm_terrain {
            push(
                RtRisk::High,
                "Deformable SCM terrain",
                "Soil Contact Model (SCM) ray-casting and mesh updates significantly reduce interactive frame rates.".into(),
            );
        }
        if proj.components.iter().any(|c| c.kind == "peri_solid") {
            push(
                RtRisk::High,
                "Peridynamics solid",
                "Peridynamic bond networks require very small time steps and heavy force evaluations.".into(),
            );
        }
        if proj.components.iter().any(|c| matches!(c.kind.as_str(), "granular" | "particle_cloud")) {
            push(
                RtRisk::High,
                "Granular / particle cloud",
                "Large particle contact populations typically run well below real-time speed.".into(),
            );
        }
        let has_fv_nozzle = proj.components.iter().any(|c| {
            c.kind == crate::gas::nozzle::KIND
                && P { comp: c, project: proj, case }.choice("model") != crate::gas::nozzle::MODEL_Q1D
        });
        if has_fv_nozzle {
            push(
                RtRisk::High,
                "2D/3D finite-volume gas nozzle",
                "Multi-dimensional finite-volume compressible flow is too expensive for interactive real-time stepping.".into(),
            );
        }

        // FEA parts
        let fe_parts: Vec<_> = proj
            .components
            .iter()
            .filter(|c| matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_line"))
            .collect();
        if !fe_parts.is_empty() {
            let unreduced = fe_parts
                .iter()
                .filter(|c| !P { comp: c, project: proj, case }.boolean("reduce"))
                .count();
            if unreduced > 0 || fe_parts.len() > 2 {
                push(
                    RtRisk::High,
                    "Full finite element parts",
                    format!(
                        "{} FE part(s) ({unreduced} without modal reduction) add many DOFs and may run slower than real time.",
                        fe_parts.len()
                    ),
                );
            } else {
                push(
                    RtRisk::Moderate,
                    "Modal-reduced FEA",
                    format!(
                        "{} modal-reduced FE part(s): real-time speed depends on mode count and time step.",
                        fe_parts.len()
                    ),
                );
            }
        }

        // Colliding rigid body count
        let colliding_bodies = proj
            .components
            .iter()
            .filter(|c| c.kind == "body" && P { comp: c, project: proj, case }.boolean("collide"))
            .count();
        if colliding_bodies >= 32 {
            push(
                RtRisk::High,
                "Many colliding bodies",
                format!("{colliding_bodies} colliding rigid bodies may saturate collision detection and contact solves."),
            );
        } else if colliding_bodies >= 12 {
            push(
                RtRisk::Moderate,
                "Moderate colliding body count",
                format!("{colliding_bodies} colliding rigid bodies may reduce real-time headroom."),
            );
        }

        // Time step
        if dt < 5e-4 {
            push(
                RtRisk::High,
                "Very small time step",
                format!("dt = {:.2e} s requires > 2000 steps per simulated second.", dt),
            );
        } else if dt < 2e-3 {
            push(
                RtRisk::Moderate,
                "Small time step",
                format!("dt = {:.2e} s requires {:.0} steps per simulated second.", dt, 1.0 / dt),
            );
        }

        // Integrator & stiff contact
        let one_sided = crate::assemble::needs_linearized_euler(proj);
        let integrator = if one_sided.is_some() {
            Integrator::EulerImplicitLinearized
        } else {
            proj.study.integrator
        };
        if proj.study.stiff_contact
            && matches!(integrator, Integrator::Hht | Integrator::Newmark | Integrator::EulerImplicit)
        {
            push(
                RtRisk::High,
                "Stiff implicit contact",
                "Stiff contact Jacobians with an implicit Newton integrator are expensive per step.".into(),
            );
        } else if matches!(integrator, Integrator::Hht | Integrator::Newmark) {
            push(
                RtRisk::Moderate,
                "Implicit Newton integrator",
                format!("{} runs multiple Newton iterations per step.", integrator.name()),
            );
        }

        // Coupled non-mechanical domains
        let has_refrig = proj.components.iter().any(|c| crate::refrig::is_refrig(&c.kind));
        let has_vt = proj.components.iter().any(|c| c.kind.starts_with("vt_"));
        let mut coupled = Vec::new();
        if scope.gas {
            coupled.push("gas");
        }
        if has_refrig {
            coupled.push("refrigeration");
        }
        if scope.circuit {
            coupled.push("circuit");
        }
        if scope.thermal {
            coupled.push("thermal");
        }
        if has_vt {
            coupled.push("valvetrain");
        }
        if !coupled.is_empty() {
            push(
                RtRisk::Moderate,
                "Coupled multiphysics domains",
                format!("Co-simulating {} alongside mechanics adds per-step overhead.", coupled.join(", ")),
            );
        }

        // Direct sparse solver warning only for larger systems so simple models stay Low risk
        let solver = proj.study.effective_solver();
        let total_bodies = proj.components.iter().filter(|c| c.kind == "body").count();
        if matches!(solver, LinearSolver::SparseQR | LinearSolver::SparseLU) && (total_bodies >= 10 || !fe_parts.is_empty()) {
            push(
                RtRisk::Moderate,
                "Direct sparse linear solver",
                format!("{} factorizes the system matrix each step; an iterative solver may be faster for larger models.", solver.name()),
            );
        }
    }

    let risk = warnings.iter().map(|w| w.level).max().unwrap_or(RtRisk::Low);
    let summary = match risk {
        RtRisk::Low => "Well suited for real-time interactive simulation.".into(),
        RtRisk::Moderate => "May run near real time; frame rate or simulation speed could dip under load.".into(),
        RtRisk::High => "Likely slower than real time; simulation will run in slow motion if steps exceed the frame budget.".into(),
        RtRisk::Unsupported => warnings
            .first()
            .map(|w| w.detail.clone())
            .unwrap_or_else(|| "Model is not supported in real-time mode.".into()),
    };

    RtAssessment {
        risk,
        warnings,
        summary,
        dt,
        has_vehicles,
        has_controls,
    }
}

/// Target visual frame interval (~60 Hz).
const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);
/// Maximum wall-clock time spent advancing physics per visual frame so the UI stays responsive.
const MAX_STEP_BUDGET: Duration = Duration::from_millis(14);
/// Maximum simulation time accumulated per visual frame (prevents spiral of death).
const MAX_SIM_CATCHUP: f64 = 0.05;
/// First-order slew time constant [s] for position/angle live controls so constraints stay smooth.
const POSITION_SLEW_TAU: f64 = 0.08;
/// Bounded recording buffer capacities.
const MAX_REC_SAMPLES: usize = 10_000;
const MAX_REC_FRAMES: usize = 1_500;

struct ControlState {
    manual: bool,
    target_val: f64,
    current: f64,
    last_deriv: f64,
    is_position: bool,
    target: ControlTarget,
}

pub(crate) fn apply_live_control(b: &mut Built, target: &ControlTarget, manual: bool, value: f64, deriv: f64) {
    let opt = manual.then_some(value);
    match target {
        ControlTarget::ChronoFn(fid) => {
            b.sim.function_set_override(*fid, manual, value, deriv);
        }
        ControlTarget::CircuitCtrl { comp, field } => {
            if let Some(rt) = b.circuit.as_mut() {
                rt.set_live_ctrl(comp, field, opt);
            }
        }
        ControlTarget::CircuitSource { comp } => {
            if let Some(rt) = b.circuit.as_mut() {
                rt.set_live_source(comp, opt);
            }
        }
        ControlTarget::CircuitPwmDuty { comp } => {
            if let Some(rt) = b.circuit.as_mut() {
                rt.set_live_pwm_duty(comp, opt);
            }
        }
        ControlTarget::CircuitConv { comp, field } => {
            if let Some(rt) = b.circuit.as_mut() {
                rt.set_live_conv(comp, field, opt);
            }
        }
        ControlTarget::CircuitLoad { comp } => {
            if let Some(rt) = b.circuit.as_mut() {
                rt.set_live_load(comp, opt);
            }
        }
        ControlTarget::PidSetpoint { comp } => {
            if let Some(ctl) = b.control.as_mut() {
                ctl.set_live_sp(comp, opt);
            }
        }
        ControlTarget::Gas { comp, key } => {
            if let Some(g) = b.gas.as_mut() {
                g.net.set_live(comp, key, opt);
            }
        }
        ControlTarget::Thermal { comp, key } => {
            if let Some(th) = b.thermal.as_mut() {
                th.set_live(comp, key, opt);
            }
        }
        ControlTarget::Refrig { comp, key } => {
            if let Some(r) = b.refrig.as_mut() {
                r.set_live(comp, key, opt);
            }
        }
        ControlTarget::Valvetrain { comp } => {
            if let Some(vt) = b.valvetrain.as_mut() {
                vt.set_live_rpm(comp, opt);
            }
        }
        ControlTarget::Cfd { comp, key } => {
            if let Some(cfd) = b.cfd.as_mut() {
                cfd.set_live(comp, key, opt);
            }
        }
    }
}

struct VehicleTrackState {
    manual: bool,
    throttle: f64,
    steering: f64,
    braking: f64,
    drive_mode: Option<i32>,
    prev_vx: f64,
    prev_vy: f64,
    prev_t: f64,
    a_long: f64,
    a_lat: f64,
    has_prev: bool,
}

impl Default for VehicleTrackState {
    fn default() -> Self {
        Self {
            manual: false,
            throttle: 0.0,
            steering: 0.0,
            braking: 0.0,
            drive_mode: None,
            prev_vx: 0.0,
            prev_vy: 0.0,
            prev_t: 0.0,
            a_long: 0.0,
            a_lat: 0.0,
            has_prev: false,
        }
    }
}

struct RecBuffer {
    time: Vec<f64>,
    data: Vec<Vec<f64>>,
    frames: Vec<Snapshot>,
    sample_stride: usize,
    frame_stride: usize,
    sample_counter: usize,
    frame_counter: usize,
}

impl RecBuffer {
    fn new(n_channels: usize) -> Self {
        Self {
            time: Vec::new(),
            data: vec![Vec::new(); n_channels],
            frames: Vec::new(),
            sample_stride: 1,
            frame_stride: 1,
            sample_counter: 0,
            frame_counter: 0,
        }
    }

    fn push(&mut self, t: f64, sample: &[f64], snap: &Snapshot) {
        if self.sample_counter % self.sample_stride == 0 {
            if self.time.len() >= MAX_REC_SAMPLES {
                // Decimate existing history by 2x to stay bounded while preserving full time span.
                self.time = self.time.iter().step_by(2).copied().collect();
                for col in &mut self.data {
                    *col = col.iter().step_by(2).copied().collect();
                }
                self.sample_stride *= 2;
            }
            self.time.push(t);
            for (col, &v) in self.data.iter_mut().zip(sample.iter()) {
                col.push(v);
            }
        }
        self.sample_counter += 1;

        if self.frame_counter % self.frame_stride == 0 {
            if self.frames.len() >= MAX_REC_FRAMES {
                self.frames = self.frames.iter().step_by(2).cloned().collect();
                self.frame_stride *= 2;
            }
            self.frames.push(snap.clone());
        }
        self.frame_counter += 1;
    }
}

fn read_vehicle_telemetry(b: &mut Built, vstates: &mut [VehicleTrackState], sim_time: f64) -> Vec<VehicleTelemetry> {
    let mut out = Vec::with_capacity(b.live_vehicles.len());
    for (i, lv) in b.live_vehicles.iter().enumerate() {
        let raw = b.sim.vehicle_get(lv.vehicle_id);
        let g = |k: usize| raw.get(k).copied().unwrap_or(0.0);
        let vx = g(3);
        let vy = g(4);
        let speed_mps = g(6);
        let yaw = g(7);
        let engine_rpm = g(10) * (60.0 / std::f64::consts::TAU);
        let engine_torque = g(11);
        let gear = g(12).round() as i32;
        let throttle = g(13);
        let steering = g(14);
        let braking = g(15);

        let (a_long, a_lat) = if let Some(vs) = vstates.get_mut(i) {
            let dt = sim_time - vs.prev_t;
            if vs.has_prev && dt > 1e-6 {
                let ax = (vx - vs.prev_vx) / dt;
                let ay = (vy - vs.prev_vy) / dt;
                let (sy, cy) = yaw.sin_cos();
                let raw_long = ax * cy + ay * sy;
                let raw_lat = -ax * sy + ay * cy;
                const ALPHA: f64 = 0.25;
                vs.a_long += ALPHA * (raw_long - vs.a_long);
                vs.a_lat += ALPHA * (raw_lat - vs.a_lat);
            }
            vs.prev_vx = vx;
            vs.prev_vy = vy;
            vs.prev_t = sim_time;
            vs.has_prev = true;
            (vs.a_long, vs.a_lat)
        } else {
            (0.0, 0.0)
        };

        out.push(VehicleTelemetry {
            comp_name: lv.comp_name.clone(),
            speed_mps,
            engine_rpm,
            gear,
            throttle,
            steering,
            braking,
            engine_torque,
            a_long,
            a_lat,
        });
    }
    out
}

fn build_and_init(
    proj: &Project,
    case: usize,
    cancel: &AtomicBool,
    log_lines: &mut Vec<String>,
    emit_log: &mut dyn FnMut(String),
) -> Result<(Built, RtInit), String> {
    let issues = crate::validate::validate(proj);
    let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(proj)).collect();
    if !errors.is_empty() {
        return Err(format!("the model is not valid:\n  • {}", errors.join("\n  • ")));
    }
    let mut b = assemble::assemble_interactive(proj, case)?;
    for l in std::mem::take(&mut b.log) {
        log_lines.push(l.clone());
        emit_log(l);
    }
    crate::control::label_units(&mut b, proj);
    crate::run::apply_study_settings(&mut b, proj, Some(cancel), &mut |l| {
        log_lines.push(l.clone());
        emit_log(l);
    });
    b.sim.initialize()?;
    let n_coords = b.sim.num_coords().unwrap_or((0, 0, 0));
    let dt = proj.study.dt.max(1e-9);
    let init = RtInit {
        visuals: b.visuals.clone(),
        channels: b
            .channels
            .iter()
            .map(|c| (c.comp.clone(), c.name.clone(), c.unit.clone()))
            .collect(),
        size: b.size,
        dt,
        body_count: b.n_bodies,
        dof_count: n_coords.1,
        vehicles: b.live_vehicles.clone(),
        controls: b.live_controls.clone(),
        vehicle_viz: b.vehicle_viz.clone(),
    };
    Ok((b, init))
}

/// Spawns the real-time interactive simulation worker thread.
///
/// Returns `(cmd_tx, event_rx, cancel_flag)`. The worker invokes `wake()` whenever an [`RtEvent`]
/// is sent so the GUI event loop can repaint immediately.
pub fn spawn_realtime(
    project: Project,
    case: usize,
    wake: Box<dyn Fn() + Send>,
) -> (Sender<RtCmd>, Receiver<RtEvent>, Arc<AtomicBool>) {
    let (cmd_tx, cmd_rx) = mpsc::channel::<RtCmd>();
    let (evt_tx, evt_rx) = mpsc::channel::<RtEvent>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = cancel.clone();

    std::thread::Builder::new()
        .name("omp-realtime".into())
        .stack_size(64 << 20)
        .spawn(move || {
            realtime_worker(project, case, cmd_rx, evt_tx, cancel_worker, wake);
        })
        .expect("failed to spawn real-time simulation thread");

    (cmd_tx, evt_rx, cancel)
}

fn realtime_worker(
    project: Project,
    case: usize,
    cmd_rx: Receiver<RtCmd>,
    evt_tx: Sender<RtEvent>,
    cancel: Arc<AtomicBool>,
    wake: Box<dyn Fn() + Send>,
) {
    let send = |evt: RtEvent| {
        let _ = evt_tx.send(evt);
        wake();
    };

    let mut proj = match crate::subassembly::flatten_for_run(&project) {
        Ok(Some(flat)) => flat,
        Ok(None) => project,
        Err(e) => {
            send(RtEvent::Error(format!("subassembly error: {e}")));
            return;
        }
    };
    // Always assemble for transient time stepping even if the project was saved with Frequency/Static/Modal.
    proj.study.kind = StudyKind::Transient;

    let mut log_lines: Vec<String> = Vec::new();
    let (mut b, init) = match build_and_init(&proj, case, &cancel, &mut log_lines, &mut |l| {
        let _ = evt_tx.send(RtEvent::Log(l));
        wake();
    }) {
        Ok(pair) => pair,
        Err(e) => {
            send(RtEvent::Error(e));
            return;
        }
    };

    let dt = init.dt;
    let mut cstates: Vec<ControlState> = b
        .live_controls
        .iter()
        .map(|c| ControlState {
            manual: false,
            target_val: c.initial,
            current: c.initial,
            last_deriv: 0.0,
            is_position: c.is_position,
            target: c.target.clone(),
        })
        .collect();
    let mut vstates: Vec<VehicleTrackState> = (0..b.live_vehicles.len())
        .map(|_| VehicleTrackState::default())
        .collect();

    send(RtEvent::Ready(Box::new(init)));

    // Initial frame at t = 0
    let _ = crate::control::sample(&mut b, 0.0);
    let init_sample = crate::run::record_sample(&mut b);
    let init_snap = crate::run::snapshot(&mut b, 0.0);
    let init_veh = read_vehicle_telemetry(&mut b, &mut vstates, 0.0);
    let mut rec = RecBuffer::new(b.channels.len());
    rec.push(0.0, &init_sample, &init_snap);
    send(RtEvent::Frame(Box::new(RtFrame {
        sim_time: 0.0,
        wall_time: 0.0,
        rtf: 1.0,
        target_speed: 1.0,
        step_ms: 0.0,
        fps: 60.0,
        snap: init_snap,
        sample: init_sample,
        vehicles: init_veh,
        paused: false,
        slow_warning: false,
    })));

    let mut paused = false;
    let mut pause_frame_sent = false;
    let mut target_speed = 1.0f64;
    let mut sim_time = 0.0f64;
    let mut wall_start = Instant::now();
    let mut last_tick = Instant::now();
    let mut sim_accum = 0.0f64;
    let mut ema_rtf = 1.0f64;
    let mut ema_step_ms = 0.0f64;
    let mut ema_fps = 60.0f64;
    let mut slow_since: Option<Instant> = None;

    loop {
        if cancel.load(Ordering::Relaxed) {
            send(RtEvent::Stopped(None));
            return;
        }

        // Drain all pending commands without blocking.
        let mut do_reset = false;
        loop {
            match cmd_rx.try_recv() {
                Ok(RtCmd::SetVehicle {
                    index,
                    manual,
                    throttle,
                    steering,
                    braking,
                }) => {
                    if let (Some(lv), Some(vs)) = (b.live_vehicles.get(index), vstates.get_mut(index)) {
                        vs.manual = manual;
                        vs.throttle = throttle.clamp(0.0, 1.0);
                        vs.steering = steering.clamp(-1.0, 1.0);
                        vs.braking = braking.clamp(0.0, 1.0);
                        let _ = b.sim.vehicle_set_inputs(
                            lv.vehicle_id,
                            vs.manual,
                            vs.throttle,
                            vs.steering,
                            vs.braking,
                        );
                    }
                }
                Ok(RtCmd::SetVehicleDriveMode { index, mode }) => {
                    if let (Some(lv), Some(vs)) = (b.live_vehicles.get(index), vstates.get_mut(index)) {
                        vs.drive_mode = Some(mode);
                        let _ = b.sim.vehicle_set_drive_mode(lv.vehicle_id, mode);
                    }
                }
                Ok(RtCmd::SetControl { id, manual, value }) => {
                    if let Some(cs) = cstates.get_mut(id) {
                        if manual && !cs.manual && cs.is_position {
                            if let ControlTarget::ChronoFn(fid) = cs.target {
                                // Start slew from the current base-function value to avoid a step discontinuity.
                                cs.current = b.sim.function_eval(fid, sim_time);
                            }
                        }
                        cs.manual = manual;
                        cs.target_val = value;
                        if !manual {
                            cs.last_deriv = 0.0;
                            apply_live_control(&mut b, &cs.target, false, 0.0, 0.0);
                        } else if !cs.is_position {
                            cs.current = value;
                            cs.last_deriv = 0.0;
                            apply_live_control(&mut b, &cs.target, true, value, 0.0);
                        } else {
                            cs.last_deriv = 0.0;
                            apply_live_control(&mut b, &cs.target, true, cs.current, 0.0);
                        }
                    }
                }
                Ok(RtCmd::SetPaused(p)) => {
                    if p != paused {
                        paused = p;
                        pause_frame_sent = false;
                    }
                    sim_accum = 0.0;
                    if paused {
                        slow_since = None;
                    }
                    last_tick = Instant::now();
                }
                Ok(RtCmd::SetSpeed(s)) => {
                    target_speed = s.clamp(0.05, 4.0);
                }
                Ok(RtCmd::Reset) => {
                    do_reset = true;
                }
                Ok(RtCmd::Stop { save_to_results }) => {
                    let out = if save_to_results {
                        let mut res = crate::run::empty_result(&proj, case);
                        res.kind = StudyKind::Transient;
                        res.channels = b
                            .channels
                            .iter()
                            .map(|c| ChannelMeta {
                                comp: c.comp.clone(),
                                name: c.name.clone(),
                                unit: c.unit.clone(),
                            })
                            .collect();
                        res.time = rec.time;
                        res.data = rec.data;
                        res.frames = rec.frames;
                        res.visuals = b.visuals.clone();
                        res.arrows = b.arrows.clone();
                        res.vehicles = b.vehicle_viz.clone();
                        res.size = b.size;
                        res.wall_time = wall_start.elapsed().as_secs_f64();
                        res.n_coords = b.sim.num_coords().unwrap_or((0, 0, 0));
                        res.log = log_lines;
                        Some(Box::new(res))
                    } else {
                        None
                    };
                    send(RtEvent::Stopped(out));
                    return;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    send(RtEvent::Stopped(None));
                    return;
                }
            }
        }

        if do_reset {
            log_lines.clear();
            match build_and_init(&proj, case, &cancel, &mut log_lines, &mut |l| {
                let _ = evt_tx.send(RtEvent::Log(l));
                wake();
            }) {
                Ok((new_b, new_init)) => {
                    b = new_b;
                    cstates = b
                        .live_controls
                        .iter()
                        .map(|c| ControlState {
                            manual: false,
                            target_val: c.initial,
                            current: c.initial,
                            last_deriv: 0.0,
                            is_position: c.is_position,
                            target: c.target.clone(),
                        })
                        .collect();
                    vstates = (0..b.live_vehicles.len())
                        .map(|_| VehicleTrackState::default())
                        .collect();
                    sim_time = 0.0;
                    sim_accum = 0.0;
                    wall_start = Instant::now();
                    last_tick = Instant::now();
                    ema_rtf = target_speed;
                    ema_step_ms = 0.0;
                    ema_fps = 60.0;
                    slow_since = None;
                    pause_frame_sent = paused;
                    send(RtEvent::Ready(Box::new(new_init)));

                    let _ = crate::control::sample(&mut b, 0.0);
                    let sample = crate::run::record_sample(&mut b);
                    let snap = crate::run::snapshot(&mut b, 0.0);
                    let vehicles = read_vehicle_telemetry(&mut b, &mut vstates, 0.0);
                    rec = RecBuffer::new(b.channels.len());
                    rec.push(0.0, &sample, &snap);
                    send(RtEvent::Frame(Box::new(RtFrame {
                        sim_time: 0.0,
                        wall_time: 0.0,
                        rtf: 0.0,
                        target_speed,
                        step_ms: 0.0,
                        fps: 60.0,
                        snap,
                        sample,
                        vehicles,
                        paused,
                        slow_warning: false,
                    })));
                    continue;
                }
                Err(e) => {
                    send(RtEvent::Error(e));
                    return;
                }
            }
        }

        let frame_start = Instant::now();
        let wall_dt = frame_start.duration_since(last_tick).as_secs_f64();
        last_tick = frame_start;

        let mut steps_done = 0usize;
        let mut step_wall_total = 0.0f64;

        if !paused {
            sim_accum = (sim_accum + wall_dt * target_speed).min((MAX_SIM_CATCHUP * target_speed.max(1.0)).max(dt));
            let slew_alpha = 1.0 - (-dt / POSITION_SLEW_TAU).exp();

            while sim_accum >= dt && frame_start.elapsed() < MAX_STEP_BUDGET {
                if cancel.load(Ordering::Relaxed) {
                    send(RtEvent::Stopped(None));
                    return;
                }
                // Smoothly slew position/angle controls toward their target each step with consistent velocity derivative.
                for cs in &mut cstates {
                    if cs.manual && cs.is_position {
                        if (cs.target_val - cs.current).abs() > 1e-9 {
                            let prev = cs.current;
                            let next_raw = prev + (cs.target_val - prev) * slew_alpha;
                            let next = if (cs.target_val - next_raw).abs() < 1e-6 {
                                cs.target_val
                            } else {
                                next_raw
                            };
                            let dv = (next - prev) / dt;
                            cs.current = next;
                            cs.last_deriv = dv;
                            apply_live_control(&mut b, &cs.target, true, cs.current, dv);
                        } else if cs.last_deriv != 0.0 {
                            cs.last_deriv = 0.0;
                            apply_live_control(&mut b, &cs.target, true, cs.current, 0.0);
                        }
                    }
                }
                let t_step = Instant::now();
                if let Err(e) = b.step(dt) {
                    send(RtEvent::Error(e));
                    return;
                }
                step_wall_total += t_step.elapsed().as_secs_f64();
                sim_accum -= dt;
                steps_done += 1;
            }
            sim_time = b.sim.time();
        }

        // Update smoothed performance metrics.
        if wall_dt > 1e-6 {
            let inst_fps = (1.0 / wall_dt).clamp(1.0, 240.0);
            ema_fps = 0.85 * ema_fps + 0.15 * inst_fps;
        }
        if steps_done > 0 {
            let inst_step_ms = (step_wall_total / steps_done as f64) * 1000.0;
            ema_step_ms = if ema_step_ms == 0.0 {
                inst_step_ms
            } else {
                0.85 * ema_step_ms + 0.15 * inst_step_ms
            };
            if wall_dt > 1e-6 {
                let inst_rtf = (steps_done as f64 * dt) / wall_dt;
                ema_rtf = 0.85 * ema_rtf + 0.15 * inst_rtf;
            }
        } else if paused {
            ema_rtf = 0.0;
        }

        // Sustained slow-warning check (> 1.0 s below 85% of target speed while unpaused).
        let slow_warning = if !paused && ema_rtf < 0.85 * target_speed {
            let start = *slow_since.get_or_insert(frame_start);
            frame_start.duration_since(start).as_secs_f64() > 1.0
        } else {
            slow_since = None;
            false
        };

        let should_emit = steps_done > 0 || (paused && !pause_frame_sent);
        if should_emit {
            if paused {
                pause_frame_sent = true;
            }
            let sample = crate::run::record_sample(&mut b);
            let snap = crate::run::snapshot(&mut b, sim_time);
            let vehicles = read_vehicle_telemetry(&mut b, &mut vstates, sim_time);
            if steps_done > 0 {
                rec.push(sim_time, &sample, &snap);
            }
            send(RtEvent::Frame(Box::new(RtFrame {
                sim_time,
                wall_time: wall_start.elapsed().as_secs_f64(),
                rtf: ema_rtf,
                target_speed,
                step_ms: ema_step_ms,
                fps: ema_fps,
                snap,
                sample,
                vehicles,
                paused,
                slow_warning,
            })));
        }

        // Sleep the remainder of the ~60 Hz frame budget (or 25 ms while paused to save CPU).
        let target_frame = if paused {
            Duration::from_millis(25)
        } else {
            FRAME_INTERVAL
        };
        if let Some(rem) = target_frame.checked_sub(frame_start.elapsed()) {
            std::thread::sleep(rem);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gears_realtime_rotates_and_tracks_live_motor_speed_override() {
        let proj = (crate::demos::demos()
            .into_iter()
            .find(|d| d.id == "gears")
            .expect("gears demo missing")
            .build)();
        let cancel = AtomicBool::new(false);
        let mut logs = Vec::new();
        let (mut b, init) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
        assert_eq!(init.controls.len(), 1, "expected 1 live motor control");
        let ctrl = &init.controls[0];

        let snap0 = crate::run::snapshot(&mut b, 0.0);
        let dt = init.dt;
        for _ in 0..100 {
            b.step(dt).unwrap();
        }
        let t1 = b.sim.time();
        let snap1 = crate::run::snapshot(&mut b, t1);
        // GearA (id 0), GearB (id 1), WheelC (id 2) must rotate relative to t=0 reference pose
        let twist = |id: usize, s: &Snapshot| {
            let q = [s.bodies[id][3], s.bodies[id][4], s.bodies[id][5], s.bodies[id][6]];
            let q0 = [snap0.bodies[id][3], -snap0.bodies[id][4], -snap0.bodies[id][5], -snap0.bodies[id][6]];
            crate::mechviz::glyph::twist_about(crate::assemble::qmul(q, q0), [0.0, 0.0, 1.0])
        };
        assert!((twist(0, &snap1) - 0.6).abs() < 0.02, "GearA should turn +0.6 rad in 0.1 s at 6 rad/s, got {}", twist(0, &snap1));
        assert!((twist(1, &snap1) + 0.3).abs() < 0.02, "GearB should turn -0.3 rad, got {}", twist(1, &snap1));
        assert!((twist(2, &snap1) + 0.4).abs() < 0.02, "WheelC should turn -0.4 rad, got {}", twist(2, &snap1));

        // Live speed override to -10 rad/s should reverse GearA/GearB/WheelC immediately
        apply_live_control(&mut b, &ctrl.target, true, -10.0, 0.0);
        for _ in 0..100 {
            b.step(dt).unwrap();
        }
        let t2 = b.sim.time();
        let snap2 = crate::run::snapshot(&mut b, t2);
        let d_a = twist(0, &snap2) - twist(0, &snap1);
        assert!((d_a + 1.0).abs() < 0.05, "GearA should turn -1.0 rad in 0.1 s at -10 rad/s, got {d_a}");
    }

    #[test]
    fn elevator_hoist_exposes_foc_drive_and_tracks_live_speed_override() {
        let proj = (crate::demos::demos()
            .into_iter()
            .find(|d| d.id == "app_elevator_hoist")
            .expect("app_elevator_hoist demo missing")
            .build)();
        let assessment = assess_realtime(&proj, 0);
        assert!(assessment.has_controls, "elevator hoist should report controllable components");
        assert_ne!(assessment.risk, RtRisk::Unsupported);

        let cancel = AtomicBool::new(false);
        let mut logs = Vec::new();
        let (mut b, init) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();

        let foc_ref = init
            .controls
            .iter()
            .find(|c| c.comp_name == "SpeedControl" && matches!(&c.target, ControlTarget::CircuitCtrl { field, .. } if field == "ref"))
            .expect("SpeedControl speed reference missing from real-time controls");
        assert_eq!(foc_ref.unit, "rpm");
        assert!(foc_ref.max >= 1500.0 && foc_ref.min <= -1500.0, "FOC slider range should cover ±764 rpm peak: [{}, {}]", foc_ref.min, foc_ref.max);

        let foc_en = init
            .controls
            .iter()
            .find(|c| c.comp_name == "SpeedControl" && matches!(&c.target, ControlTarget::CircuitCtrl { field, .. } if field == "enable"))
            .expect("SpeedControl drive enable missing from real-time controls");
        assert_eq!((foc_en.min, foc_en.max), (0.0, 1.0));
        assert!((foc_en.initial - 1.0).abs() < 1e-6);

        assert!(
            init.controls.iter().any(|c| c.comp_name == "HoldingBrake" && matches!(c.target, ControlTarget::ChronoFn(_))),
            "HoldingBrake control missing"
        );
        assert!(
            init.controls.iter().any(|c| c.comp_name == "Vdc" && matches!(c.target, ControlTarget::CircuitSource { .. })),
            "Vdc source control missing"
        );

        let car_z_idx = init
            .channels
            .iter()
            .position(|(comp, name, _)| comp == "Car" && name == "position z")
            .expect("Car position z channel missing");
        let motor_w_idx = init
            .channels
            .iter()
            .position(|(comp, name, _)| comp == "Motor" && name == "speed")
            .expect("Motor speed channel missing");

        let dt = init.dt;
        let z0 = crate::run::record_sample(&mut b)[car_z_idx];

        // Override SpeedControl to +400 rpm (enabled) and verify elevator rises and motor tracks positive speed
        apply_live_control(&mut b, &foc_en.target, true, 1.0, 0.0);
        apply_live_control(&mut b, &foc_ref.target, true, 400.0, 0.0);
        for _ in 0..200 {
            b.step(dt).unwrap();
        }
        let s1 = crate::run::record_sample(&mut b);
        assert!(s1[car_z_idx] > z0 + 0.01, "Car should rise under +400 rpm live FOC override (z0={z0}, z1={})", s1[car_z_idx]);
        assert!(s1[motor_w_idx] > 10.0, "Motor speed should be positive under +400 rpm live FOC override, got {}", s1[motor_w_idx]);

        // Reverse SpeedControl live to -400 rpm and verify motor reverses
        apply_live_control(&mut b, &foc_ref.target, true, -400.0, 0.0);
        for _ in 0..400 {
            b.step(dt).unwrap();
        }
        let s2 = crate::run::record_sample(&mut b);
        assert!(s2[motor_w_idx] < -10.0, "Motor speed should reverse under -400 rpm live FOC override, got {}", s2[motor_w_idx]);

        // Switch back to Auto cleanly (restores original FnSpec without error)
        apply_live_control(&mut b, &foc_ref.target, false, 0.0, 0.0);
        apply_live_control(&mut b, &foc_en.target, false, 0.0, 0.0);
        for _ in 0..10 {
            b.step(dt).unwrap();
        }
    }

    #[test]
    fn controllable_kinds_cover_all_domains() {
        for kind in [
            "motor_rot",
            "motor_lin",
            "motor_speed",
            "motor_angle",
            "torque_source",
            "applied_torque",
            "lin_actuator",
            "hydraulic_actuator",
            "force",
            "joint_brake",
            "clutch",
            "brake",
            "engine",
            "prescribed_motion",
            "tsda",
            "rsda",
            "trajectory",
            "pressure",
            "temperature_bc",
            "heat_flux_bc",
            "convection_bc",
            "radiation_bc",
            "heat_source",
            "el_foc",
            "el_dc_ctrl",
            "el_vhz",
            "el_afe_ctrl",
            "el_dab_ctrl",
            "el_vsource",
            "el_isource",
            "el_pwm",
            "el_half_bridge",
            "el_hbridge",
            "el_inverter3",
            "el_pmsm",
            "el_induction",
            "el_dc_motor",
            "el_voice_coil",
            "el_pv",
            "ctl_pid",
            "gas_ecu",
            "gas_throttle",
            "gas_valve",
            "gas_orifice",
            "gas_injector",
            "gas_source",
            "th_heat_source",
            "th_flow",
            "th_temperature",
            "th_convection",
            "ref_compressor",
            "ref_valve",
            "ref_evaporator",
            "ref_condenser",
            "vt_cam",
            "vt_actuator",
            "cfd_domain",
            "cfd_rotor",
            "cfd_inlet",
        ] {
            assert!(is_controllable_kind(kind), "expected {kind} to be classified as controllable");
        }
    }
}

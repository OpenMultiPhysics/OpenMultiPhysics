//! Interactive real-time physics simulation ("video game mode").
//!
//! Provides:
//! * [`assess_realtime`] — static complexity assessment that classifies whether a model is
//!   expected to sustain real-time stepping (`RtRisk::Low`, `Moderate`, `High`, or `Unsupported`).
//! * [`spawn_realtime`] — spawns a wall-clock-paced background simulation worker that streams
//!   60 Hz [`RtFrame`] snapshots, channel samples, and vehicle telemetry to the GUI while
//!   applying live [`RtCmd`] inputs (vehicle throttle/steering/braking/drive mode, motor/actuator
//!   overrides, pause/speed/reset/stop).

use crate::assemble::{self, Built, MultiRateState, P, Visual};
use crate::model::{FnSpec, Integrator, LinearSolver, Project, StudyKind};
use crate::run::{CaseResult, ChannelMeta, Snapshot, SnapshotMask};
use crate::vehicle::VehicleViz;
use std::sync::{Arc, Mutex};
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
    /// SPH emitter / wall temperature (`sph_inlet`, `sph_body`).
    Sph { comp: String, key: String },
    /// Magnetics open-circuit winding / MMF source (`mag_mmf`, `mag_winding`).
    Mag { comp: String, key: String },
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

/// Per-frame live electromagnetic summary telemetry for real-time HUD / Magnetics readout.
///
/// Units: `peak_b_t` [T], `stored_energy_j` [J], `core_loss_w` [W], `eddy_loss_w` [W],
/// `copper_loss_w` [W], `max_em_force_or_torque` [N or N·m].
#[derive(Clone, Debug, Default)]
pub struct RtMagTelemetry {
    pub peak_b_t: f64,
    pub stored_energy_j: f64,
    pub core_loss_w: f64,
    pub eddy_loss_w: f64,
    pub copper_loss_w: f64,
    pub max_em_force_or_torque: f64,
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
    /// Whether the assembled model contains 3D visual entities (rigid/FE bodies, vehicles, particles, terrain, or 2D/3D magnetic FE domains).
    pub has_3d: bool,
    /// Active physics domain labels (e.g. "Electrical", "Thermal", "Gas", "Refrigeration", "Magnetics", "Control").
    pub domains: Vec<String>,
    /// Recommended initial simulation speed multiplier [sim s / wall s] (`1.0` for mechanical / standard timescales).
    pub default_speed: f64,
    /// Recommended rolling live-plot window span [sim s] (`10.0` for standard timescales).
    pub default_window_s: f64,
    /// Static 0D/2D/axisymmetric magnetics mesh, layout, and B-H curve templates (empty frame vectors).
    pub mag_static: Option<crate::mag::viz::MagViz>,
    /// Static 3D magnetics mesh, probe, and coil templates (empty frame vectors).
    pub mag_3d_static: Option<crate::mag::viz::Mag3dViz>,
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
    /// Live 2D planar / sliding-band / axisymmetric magnetic field frames matching `RtInit::mag_static`.
    pub mag_2d_frames: Vec<crate::mag::viz::MagFrame>,
    /// Live 3D magnetic field frames matching `RtInit::mag_3d_static`.
    pub mag_3d_frames: Vec<crate::mag::viz::Mag3dFrame>,
    /// Live single-frame snapshot of circuit-native magnetic devices (solenoids, saturable inductors, transformers, actuators).
    pub mag_devices: Option<crate::mag::viz::MagViz>,
    /// Combined live electromagnetic summary telemetry when `b.mag` or dedicated circuit-native magnetic devices are present.
    pub mag_telemetry: Option<RtMagTelemetry>,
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
    /// Enables or disables opt-in result recording into `RecBuffer` (default `false`; decimated to `<= 20 Hz`).
    SetRecording(bool),
    /// Updates which optional snapshot overlays (FE stress, plasticity, contacts, magnetics) are captured.
    SetSnapshotMask(SnapshotMask),
    /// Restricts per-frame channel probe evaluation to the listed channel indices while recording is off.
    SetWatchedChannels(Vec<usize>),
    /// Enables or disables the real-time fast solver profile (default `true` on real-time start).
    SetFastProfile(bool),
    /// Enables or disables strictly real-time lock-free asynchronous slow-domain background workers (`omp-rt-slow`).
    SetAsyncSlowWorkers(bool),
    Reset,
    Stop {
        save_to_results: bool,
    },
}

/// Handle to a running real-time simulation worker thread.
///
/// Lifecycle events (`Ready`, `Log`, `Error`, `Stopped`) arrive on `rx`, while high-rate visual
/// frames are published through a lock-protected latest-frame mailbox (`take_latest_frame`) so
/// stale frames never queue up in an unbounded channel.
pub struct RealtimeHandle {
    pub cmd: Sender<RtCmd>,
    pub rx: Receiver<RtEvent>,
    pub cancel: Arc<AtomicBool>,
    latest_frame: Arc<Mutex<Option<Box<RtFrame>>>>,
}

impl RealtimeHandle {
    /// Takes the latest produced frame from the mailbox, if a new one arrived since the last call.
    pub fn take_latest_frame(&self) -> Option<Box<RtFrame>> {
        self.latest_frame.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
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
            // Magnetics (open-circuit windings / MMF sources)
            | "mag_mmf"
            | "mag_winding"
            // Valvetrain
            | "vt_cam"
            | "vt_actuator"
            // CFD & SPH
            | "cfd_domain"
            | "cfd_rotor"
            | "cfd_inlet"
            | "sph_inlet"
            | "sph_body"
    )
}

/// Returns `true` when the project contains Chrono mechanical / multibody / FEA / vehicle components
/// (as opposed to pure Rust domain solvers such as circuits, thermal networks, gas dynamics,
/// refrigeration loops, magnetics, control blocks, valvetrains, or CFD).
fn has_chrono_mechanics(proj: &Project) -> bool {
    proj.components.iter().any(|c| {
        let k = c.kind.as_str();
        !crate::circuit::is_circuit(k)
            && !crate::mag::is_magnetic(k)
            && !crate::thermal_net::is_thermal(k)
            && !crate::gas::is_gas(k)
            && !crate::chem::is_chem(k)
            && !crate::wbm_link::is_wbm(k)
            && !crate::wbm_link::is_acoustic(k)
            && !crate::refrig::is_refrig(k)
            && !crate::hyd::is_hyd(k)
            && !crate::control::is_control(k)
            && !crate::cfd::is_cfd(k)
            && !crate::sph::is_sph(k)
            && !crate::valvetrain::is_vt(k)
    })
}

/// Returns human-readable labels for the active physics domains in `proj`.
fn active_domains(proj: &Project, has_chrono_mech: bool) -> Vec<String> {
    let mut out = Vec::new();
    if has_chrono_mech {
        out.push("Mechanics".into());
    }
    if proj.components.iter().any(|c| crate::circuit::is_circuit(&c.kind)) {
        out.push("Electrical".into());
    }
    if proj.components.iter().any(|c| crate::thermal_net::is_thermal(&c.kind)) {
        out.push("Thermal".into());
    }
    if proj.components.iter().any(|c| crate::gas::is_gas(&c.kind)) {
        out.push("Gas".into());
    }
    if proj.components.iter().any(|c| crate::refrig::is_refrig(&c.kind)) {
        out.push("Refrigeration".into());
    }
    if proj.components.iter().any(|c| crate::mag::is_magnetic(&c.kind)) {
        out.push("Magnetics".into());
    }
    if proj.components.iter().any(|c| crate::control::is_control(&c.kind)) {
        out.push("Control".into());
    }
    if proj.components.iter().any(|c| crate::valvetrain::is_vt(&c.kind)) {
        out.push("Valvetrain".into());
    }
    if proj.components.iter().any(|c| crate::cfd::is_cfd(&c.kind)) {
        out.push("CFD".into());
    }
    if proj.components.iter().any(|c| crate::sph::is_sph(&c.kind)) {
        out.push("SPH".into());
    }
    out
}

/// Snaps a positive finite value to the nearest 1–2–5 decade number (`{1, 2, 5} × 10^k`).
fn snap_125(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log10().floor();
    let base = 10.0_f64.powf(exp);
    let m = x / base;
    let snapped = if m < 1.5 {
        1.0
    } else if m < 3.5 {
        2.0
    } else if m < 7.5 {
        5.0
    } else {
        10.0
    };
    snapped * base
}

/// Picks a comfortable default simulation speed multiplier [sim s / wall s] for interactive stepping.
///
/// Mechanical / standard-timescale models always start at `1.0×` real time. Pure non-mechanical
/// models with microsecond/nanosecond steps (e.g. switching converters, RC/CMOS circuits) start in
/// calibrated slow motion so transients unfold smoothly at 60 Hz, while multi-hour thermal /
/// refrigeration models start accelerated so slow responses update every frame.
fn recommended_speed(dt: f64, t_end: f64, has_chrono_mech: bool) -> f64 {
    if has_chrono_mech {
        return 1.0;
    }
    let dt = dt.max(1e-15);
    let t_span = if t_end.is_finite() && t_end > 0.0 { t_end } else { 10.0 };
    if (5e-4..=0.1).contains(&dt) && (0.5..=180.0).contains(&t_span) {
        return 1.0;
    }
    if dt < 5e-4 || t_span < 0.5 {
        let lo = (30.0 * dt).min(1.0);
        let hi = (600.0 * dt).min(1.0).max(lo);
        snap_125((t_span / 10.0).clamp(lo, hi)).clamp(1e-12, 1.0)
    } else {
        let lo = (30.0 * dt).max(1.0);
        let hi = if dt >= 0.25 {
            (120.0 * dt).max(lo)
        } else {
            (600.0 * dt).max(lo)
        };
        snap_125((t_span / 30.0).clamp(lo, hi)).clamp(1.0, 1e6)
    }
}

/// Picks a rolling plot window span [sim s] matching `default_speed` (~10 wall seconds wide).
fn recommended_window_s(default_speed: f64) -> f64 {
    if (default_speed - 1.0).abs() < 1e-9 {
        10.0
    } else {
        snap_125(10.0 * default_speed)
    }
}

/// Assesses the computational complexity and compatibility of `project` for interactive real-time simulation.
pub fn assess_realtime(project: &Project, case: usize) -> RtAssessment {
    let flat_owned = crate::subassembly::flatten_for_run(project).ok().flatten();
    let resolved = flat_owned.as_ref().unwrap_or(project).resolve_choice_params(case);
    let proj = resolved.as_ref();
    let scope = crate::scope::RunScope::of(proj);
    let dt = proj.study.dt.max(crate::scope::min_dt_for(proj));
    let has_chrono_mech = has_chrono_mechanics(proj);
    let has_steppable = scope.mech || scope.circuit || scope.thermal || scope.gas || scope.magnetic;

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
            "Add components before starting real-time mode.".into(),
        );
    } else if crate::chem::has_chem(proj) {
        push(
            RtRisk::Unsupported,
            "Chemistry study",
            "Cantera chemistry studies run standalone sweeps or batch reactors and cannot step interactively.".into(),
        );
    } else if scope.wbm && !has_steppable {
        push(
            RtRisk::Unsupported,
            "Acoustics-only model",
            "Wave-Based Method (WBM) acoustic models are solved in the frequency domain and cannot step interactively.".into(),
        );
    } else if !has_steppable {
        push(
            RtRisk::Unsupported,
            "No transient physics",
            "Real-time interactive mode requires at least one time-stepping physics domain (mechanics, electrical, thermal, gas, refrigeration, or magnetics).".into(),
        );
    } else if proj.study.kind != StudyKind::Transient {
        push(
            RtRisk::Unsupported,
            "Non-transient study",
            format!(
                "Study type is '{}' — switch Study Type to Transient (time domain) in Run Setup to run interactively in real time.",
                proj.study.kind.name()
            ),
        );
    } else {
        // ---- High-risk features across domains
        if proj.components.iter().any(|c| c.kind == "cfd_domain") {
            push(
                RtRisk::High,
                "omp-lbm CFD domain",
                "Lattice-Boltzmann CFD co-simulation is much slower than real time.".into(),
            );
        }
        if proj.components.iter().any(|c| c.kind == "mag_domain_3d") {
            push(
                RtRisk::High,
                "3D magnetic FE domain",
                "3D finite-element electromagnetic solves are typically slower than real time.".into(),
            );
        } else if proj
            .components
            .iter()
            .any(|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi"))
        {
            push(
                RtRisk::Moderate,
                "2D/axisymmetric magnetic FE domain",
                "Per-step magnetic finite-element solves may reduce real-time headroom.".into(),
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

        // Chrono-mechanics-specific step, integrator, coupling, and linear-solver heuristics
        if has_chrono_mech {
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

            // Coupled non-mechanical domains alongside mechanics
            let has_refrig = proj.components.iter().any(|c| crate::refrig::is_refrig(&c.kind));
            let has_vt = proj.components.iter().any(|c| crate::valvetrain::is_vt(&c.kind));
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
            if scope.magnetic {
                coupled.push("magnetics");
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
/// Minimum interval between opt-in recording buffer captures (<= 20 Hz).
const REC_MIN_INTERVAL: Duration = Duration::from_millis(50);
/// Default real-time VI solver iteration cap when Fast RT profile is active.
const RT_FAST_VI_CAP: usize = 200;
/// Maximum simulation time accumulated per visual frame (prevents spiral of death).
const MAX_SIM_CATCHUP: f64 = 0.05;
/// First-order slew time constant [s] for position/angle live controls so constraints stay smooth.
const POSITION_SLEW_TAU: f64 = 0.08;
/// Bounded recording buffer capacities.
const MAX_REC_SAMPLES: usize = 10_000;
const MAX_REC_FRAMES: usize = 1_500;

/// Captured `t = 0` state for fast in-place reset without Chrono teardown / re-assembly.
struct RtInitialState {
    thermal: Option<crate::thermal_net::Runtime>,
    mr: MultiRateState,
}

impl RtInitialState {
    fn domains_support_in_place(b: &Built) -> bool {
        b.circuit.is_none()
            && b.thermal.as_ref().is_none_or(|t| t.surfs.is_empty() && t.pumps.is_empty())
            && b.control.as_ref().is_none_or(|c| c.can_reset_in_place())
            && b.gas.is_none()
            && b.cfd.is_none()
            && b.sph.is_none()
            && b.refrig.is_none()
            && b.hyd.is_none()
            && b.rom.is_none()
            && b.mag.is_none()
            && b.hydro.is_none()
            && b.sensors.as_ref().is_none_or(|s| s.can_reset_in_place())
            && b.mpm.is_none()
            && b.vbd.is_none()
            && b.valvetrain.is_none()
            && b.vehicle_viz.is_empty()
            && b.clouds.is_empty()
            && b.terrains.is_empty()
            && b.live_vehicles.is_empty()
    }

    fn capture(b: &mut Built) -> Option<Self> {
        if !Self::domains_support_in_place(b) {
            return None;
        }
        b.sim.state_save().ok()?;
        Some(Self {
            thermal: b.thermal.clone(),
            mr: b.mr.clone(),
        })
    }

    /// Attempts fast in-place restore to `t = 0`; returns `true` if restored, `false` to fall back
    /// to a full `build_and_init` rebuild.
    fn try_restore(&self, b: &mut Built, proj: &Project, cstates: &[ControlState]) -> bool {
        if b.sim.activity_probe().n_contacts != 0 {
            return false;
        }
        // Clear live overrides before restoring so Chrono's internal Update() sees t = 0 functions.
        for cs in cstates {
            apply_live_control(b, &cs.target, false, 0.0, 0.0);
        }
        if b.sim.state_restore().is_err() {
            return false;
        }
        b.sim.set_gravity(proj.study.gravity);
        b.thermal = self.thermal.clone();
        b.mr = self.mr.clone();
        if let Some(s) = b.sensors.as_mut() {
            s.reset_state();
        }
        if let Some(td) = b.tendon.as_mut() {
            td.reset_state();
            let _ = td.pre_step(&mut b.sim, 0.0);
        }
        if let Some(he) = b.hydroelastic.as_mut() {
            he.reset_state();
            let _ = he.pre_step(&mut b.sim, 0.0);
        }
        if let Some(c) = b.control.as_mut() {
            c.reset_state();
        }
        let _ = crate::control::sample(b, 0.0);
        b.log.clear();
        true
    }
}

struct ControlState {
    manual: bool,
    initial: f64,
    target_val: f64,
    current: f64,
    last_deriv: f64,
    is_position: bool,
    target: ControlTarget,
    /// Original `FnSpec` for targets (such as magnetics `set_input`) that do not keep a saved copy internally.
    orig_fn: Option<FnSpec>,
    /// True once the user has manually overridden this control at least once since launch/reset.
    ever_overridden: bool,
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
        ControlTarget::Sph { comp, key } => {
            if let Some(sph) = b.sph.as_mut() {
                sph.set_live(comp, key, opt);
            }
        }
        ControlTarget::Mag { comp, key } => {
            if manual && let Some(m) = b.mag.as_mut() {
                m.set_input(comp, key, value);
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
    flow_frames: Vec<crate::gas::viz::FlowFrame>,
    energy: Vec<[f64; 4]>,
    sample_stride: usize,
    frame_stride: usize,
    sample_counter: usize,
    frame_counter: usize,
    /// Soil deltas from skipped/decimated frames, folded into the next kept frame so saved
    /// real-time recordings never drop deformable-terrain ruts.
    pending_soil: crate::run::SoilAccum,
    has_pending_soil: bool,
}

impl RecBuffer {
    fn new(n_channels: usize) -> Self {
        Self {
            time: Vec::new(),
            data: vec![Vec::new(); n_channels],
            frames: Vec::new(),
            flow_frames: Vec::new(),
            energy: Vec::new(),
            sample_stride: 1,
            frame_stride: 1,
            sample_counter: 0,
            frame_counter: 0,
            pending_soil: crate::run::SoilAccum::default(),
            has_pending_soil: false,
        }
    }

    fn merge_soil_under(older: &[Vec<crate::run::TerrainTile>], newer: &mut Vec<Vec<crate::run::TerrainTile>>) {
        if older.iter().all(|v| v.is_empty()) {
            return;
        }
        let mut acc = crate::run::SoilAccum::default();
        acc.apply(older);
        acc.apply(newer);
        *newer = acc.snapshot_tiles();
    }

    /// Appends one sample/frame point, decimating by 2x when bounded capacity is reached.
    /// Returns `(pushed_sample, compacted_samples)` so side-recorders can stay aligned with `time`.
    fn push(
        &mut self,
        t: f64,
        sample: &[f64],
        snap: &Snapshot,
        flow_frame: Option<crate::gas::viz::FlowFrame>,
        energy_sample: [f64; 4],
    ) -> (bool, bool) {
        let mut pushed_sample = false;
        let mut compacted_samples = false;
        if self.sample_counter % self.sample_stride == 0 {
            if self.time.len() >= MAX_REC_SAMPLES {
                // Decimate existing history by 2x to stay bounded while preserving full time span.
                self.time = self.time.iter().step_by(2).copied().collect();
                for col in &mut self.data {
                    *col = col.iter().step_by(2).copied().collect();
                }
                if !self.flow_frames.is_empty() {
                    self.flow_frames = self.flow_frames.iter().step_by(2).cloned().collect();
                }
                self.energy = self.energy.iter().step_by(2).copied().collect();
                self.sample_stride *= 2;
                compacted_samples = true;
            }
            self.time.push(t);
            for (col, &v) in self.data.iter_mut().zip(sample.iter()) {
                col.push(v);
            }
            if let Some(ff) = flow_frame {
                self.flow_frames.push(ff);
            }
            self.energy.push(energy_sample);
            pushed_sample = true;
        }
        self.sample_counter += 1;

        if self.frame_counter % self.frame_stride == 0 {
            if self.frames.len() >= MAX_REC_FRAMES {
                let old = std::mem::take(&mut self.frames);
                let mut kept = Vec::with_capacity(old.len().div_ceil(2));
                let mut carry: Option<Vec<Vec<crate::run::TerrainTile>>> = None;
                for (idx, mut f) in old.into_iter().enumerate() {
                    if idx % 2 == 0 {
                        if let Some(prev_soil) = carry.take() {
                            Self::merge_soil_under(&prev_soil, &mut f.soil);
                        }
                        kept.push(f);
                    } else if f.soil.iter().any(|v| !v.is_empty()) {
                        carry = Some(f.soil);
                    }
                }
                if let Some(tail_soil) = carry {
                    let mut merged = crate::run::SoilAccum::default();
                    merged.apply(&tail_soil);
                    if self.has_pending_soil {
                        merged.apply(&self.pending_soil.snapshot_tiles());
                    }
                    self.pending_soil = merged;
                    self.has_pending_soil = true;
                }
                self.frames = kept;
                self.frame_stride *= 2;
            }
            let mut kept_snap = snap.clone();
            if self.has_pending_soil {
                self.pending_soil.apply(&kept_snap.soil);
                kept_snap.soil = self.pending_soil.snapshot_tiles();
                self.pending_soil.reset();
                self.has_pending_soil = false;
            }
            self.frames.push(kept_snap);
        } else if self.pending_soil.apply(&snap.soil) {
            self.has_pending_soil = true;
        }
        self.frame_counter += 1;
        (pushed_sample, compacted_samples)
    }
}

type LiveMagPayload = (
    Vec<crate::mag::viz::MagFrame>,
    Vec<crate::mag::viz::Mag3dFrame>,
    Option<crate::mag::viz::MagViz>,
    Option<RtMagTelemetry>,
);

/// Captures live 2D/3D magnetic field frames, circuit-native magnetic device snapshots, and
/// combined electromagnetic summary telemetry at `sim_time`.
fn capture_live_mag(
    b: &Built,
    cmag: Option<&crate::circuit::link::CircuitMagRecorder>,
    sim_time: f64,
) -> LiveMagPayload {
    let (mag_2d_frames, mag_3d_frames, mag_summary) = match b.mag.as_ref() {
        Some(m) => {
            let (f2, f3, summary) = m.capture_live_frames(sim_time);
            (f2, f3, Some(summary))
        }
        None => (Vec::new(), Vec::new(), None),
    };

    let mag_devices = match (cmag, b.circuit.as_ref()) {
        (Some(cm), Some(rt)) if cm.has_devices() => cm.snapshot_latest(rt, sim_time),
        _ => None,
    };

    let has_dedicated_device = mag_devices
        .as_ref()
        .is_some_and(|mv| mv.devices.iter().any(|d| d.dedicated));

    let mag_telemetry = if mag_summary.is_some() || has_dedicated_device {
        let mut tel = if let Some(s) = mag_summary {
            RtMagTelemetry {
                peak_b_t: s[0],
                stored_energy_j: s[1],
                core_loss_w: s[2],
                eddy_loss_w: s[3],
                copper_loss_w: s[4],
                max_em_force_or_torque: s[5],
            }
        } else {
            RtMagTelemetry::default()
        };

        if let Some(mv) = mag_devices.as_ref() {
            for dev in &mv.devices {
                if let Some(f) = dev.frames.last() {
                    if f.b_t.is_finite() {
                        tel.peak_b_t = tel.peak_b_t.max(f.b_t.abs());
                    }
                    if f.energy_j.is_finite() {
                        tel.stored_energy_j += f.energy_j.max(0.0);
                    }
                    if f.core_loss_w.is_finite() {
                        tel.core_loss_w += f.core_loss_w.max(0.0);
                    }
                    if f.copper_loss_w.is_finite() {
                        tel.copper_loss_w += f.copper_loss_w.max(0.0);
                    }
                    let em = f.force_n.abs().max(f.torque_nm.abs());
                    if em.is_finite() {
                        tel.max_em_force_or_torque = tel.max_em_force_or_torque.max(em);
                    }
                }
            }
        }

        Some(tel)
    } else {
        None
    };

    (mag_2d_frames, mag_3d_frames, mag_devices, mag_telemetry)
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

/// Estimates `(initial, min, max)` slider bounds for a `FnSpec` over `[0, t_end]`,
/// falling back to `[dmin, dmax]` when the function is zero or flat.
fn fn_spec_bounds(f: &FnSpec, t_end: f64, dmin: f64, dmax: f64) -> (f64, f64, f64) {
    let span = if t_end.is_finite() && t_end > 0.0 { t_end } else { 1.0 };
    let init = f.eval(0.0);
    let mut lo = init;
    let mut hi = init;
    for i in 1..=32 {
        let v = f.eval(span * i as f64 / 32.0);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let peak = lo.abs().max(hi.abs());
    let (min, mut max) = if peak > 1e-12 {
        let pad = (peak * 2.0).max(1.0);
        (lo.min(-pad).min(dmin), hi.max(pad).max(dmax))
    } else {
        (dmin, dmax)
    };
    if max <= min {
        max = min + 1.0;
    }
    (init.clamp(min, max), min, max)
}

/// Appends live controls for open-circuit magnetics windings / MMF sources (`mag_mmf`, `mag_winding`)
/// and returns a parallel vector of saved `FnSpec`s (indexed by `LiveControl::id`) for Auto restore.
fn register_mag_live_controls(b: &mut Built, proj: &Project, case: usize) -> Vec<Option<FnSpec>> {
    let mut orig_fns: Vec<Option<FnSpec>> = vec![None; b.live_controls.len()];
    if b.mag.is_none() {
        return orig_fns;
    }
    let t_end = proj.study.t_end;
    for c in &proj.components {
        if !matches!(c.kind.as_str(), "mag_mmf" | "mag_winding") {
            continue;
        }
        // Only register when p/n are NOT wired to an electrical circuit (wired coils are driven by circuit sources).
        let elec_wired = proj.connections.iter().any(|cn| {
            (cn.a.comp == c.id && matches!(cn.a.interface.as_str(), "p" | "n"))
                || (cn.b.comp == c.id && matches!(cn.b.interface.as_str(), "p" | "n"))
        });
        if elec_wired {
            continue;
        }
        let p = P { comp: c, project: proj, case };
        let (key, label, unit, fn_spec, dmin, dmax) = if c.kind == "mag_mmf" && p.choice("mode") == "Imposed MMF" {
            ("mmf", "Imposed MMF", "A·turns", p.func("mmf"), -500.0, 500.0)
        } else {
            ("i_src", "Winding current", "A", p.func("i_src"), -20.0, 20.0)
        };
        let (initial, min, max) = fn_spec_bounds(&fn_spec, t_end, dmin, dmax);
        let id = b.live_controls.len();
        b.live_controls.push(LiveControl {
            id,
            comp_id: c.id,
            comp_name: c.name.clone(),
            comp_kind: c.kind.clone(),
            label: label.into(),
            unit: unit.into(),
            min,
            max,
            initial,
            target: ControlTarget::Mag {
                comp: c.name.clone(),
                key: key.into(),
            },
            is_position: false,
        });
        orig_fns.push(Some(fn_spec));
    }
    orig_fns
}

fn build_and_init(
    proj: &Project,
    case: usize,
    cancel: &AtomicBool,
    log_lines: &mut Vec<String>,
    emit_log: &mut dyn FnMut(String),
) -> Result<(Built, RtInit, Vec<Option<FnSpec>>), String> {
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
    let orig_fns = register_mag_live_controls(&mut b, proj, case);
    let n_coords = b.sim.num_coords().unwrap_or((0, 0, 0));
    let dt = proj.study.dt.max(crate::scope::min_dt_for(proj));
    let has_chrono_mech = has_chrono_mechanics(proj);
    let (mag_static, mag_3d_static) = b
        .mag
        .as_ref()
        .map(|m| m.viz_static_templates())
        .unwrap_or((None, None));
    let has_3d = !b.visuals.is_empty()
        || b.mag
            .as_ref()
            .is_some_and(|m| m.has_3d_domains() || m.has_2d_or_axi_domains());
    let domains = active_domains(proj, has_chrono_mech);
    let default_speed = recommended_speed(dt, proj.study.t_end, has_chrono_mech);
    let default_window_s = recommended_window_s(default_speed);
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
        has_3d,
        domains,
        default_speed,
        default_window_s,
        mag_static,
        mag_3d_static,
    };
    Ok((b, init, orig_fns))
}

/// Spawns the real-time interactive simulation worker thread with a latest-frame mailbox.
///
/// The worker writes 60 Hz visual frames into [`RealtimeHandle::take_latest_frame`] (overwriting
/// unread stale frames in place rather than queuing them in `mpsc`) and invokes `wake()` so the
/// GUI repaints promptly.
pub fn spawn_realtime_handle(
    project: Project,
    case: usize,
    wake: Box<dyn Fn() + Send>,
) -> RealtimeHandle {
    let (cmd_tx, cmd_rx) = mpsc::channel::<RtCmd>();
    let (evt_tx, evt_rx) = mpsc::channel::<RtEvent>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = cancel.clone();
    let latest_frame = Arc::new(Mutex::new(None::<Box<RtFrame>>));
    let mailbox_worker = latest_frame.clone();

    std::thread::Builder::new()
        .name("omp-realtime".into())
        .stack_size(64 << 20)
        .spawn(move || {
            realtime_worker(project, case, cmd_rx, evt_tx, Some(mailbox_worker), cancel_worker, wake);
        })
        .expect("failed to spawn real-time simulation thread");

    RealtimeHandle {
        cmd: cmd_tx,
        rx: evt_rx,
        cancel,
        latest_frame,
    }
}

/// Spawns the real-time interactive simulation worker thread using the legacy event-channel API.
///
/// Returns `(cmd_tx, event_rx, cancel_flag)`. Prefer [`spawn_realtime_handle`] for interactive UI
/// consumers to avoid queuing stale frames in `event_rx`.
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
            realtime_worker(project, case, cmd_rx, evt_tx, None, cancel_worker, wake);
        })
        .expect("failed to spawn real-time simulation thread");

    (cmd_tx, evt_rx, cancel)
}

fn reclaim_async_slow_worker(
    b: &mut Built,
    async_slow: &mut Option<crate::realtime_async::AsyncSlowCoordinator>,
    cstates: &[ControlState],
) {
    if let Some(mut coord) = async_slow.take() {
        coord.shutdown_and_reclaim(b);
        for cs in cstates {
            if matches!(
                cs.target,
                ControlTarget::Cfd { .. } | ControlTarget::Sph { .. }
            ) {
                apply_live_control(b, &cs.target, cs.manual, cs.current, cs.last_deriv);
            }
        }
    }
}

fn fill_async_fast_live_controls(
    slot: &mut crate::realtime_async::FastStateSlot,
    cstates: &[ControlState],
) {
    slot.live_controls.clear();
    for cs in cstates {
        let manual_val = cs.manual.then_some(cs.current);
        match &cs.target {
            ControlTarget::Cfd { comp, key } => {
                slot.live_controls.push(crate::realtime_async::SlowLiveControlState {
                    target: crate::realtime_async::SlowLiveTarget::Cfd,
                    comp: comp.clone(),
                    key: key.clone(),
                    manual_val,
                });
            }
            ControlTarget::Sph { comp, key } => {
                slot.live_controls.push(crate::realtime_async::SlowLiveControlState {
                    target: crate::realtime_async::SlowLiveTarget::Sph,
                    comp: comp.clone(),
                    key: key.clone(),
                    manual_val,
                });
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_async_slow_worker(
    b: &mut Built,
    proj: &Project,
    dt: f64,
    enabled: bool,
    paused: bool,
    cstates: &[ControlState],
    async_slow: &mut Option<crate::realtime_async::AsyncSlowCoordinator>,
    evt_tx: &Sender<RtEvent>,
    log_lines: &mut Vec<String>,
    wake: &dyn Fn(),
) {
    let mut emit_diag = |msg: String| {
        log_lines.push(msg.clone());
        let _ = evt_tx.send(RtEvent::Log(msg));
        wake();
    };
    if !enabled {
        if async_slow.is_some() {
            reclaim_async_slow_worker(b, async_slow, cstates);
            emit_diag(
                "Real-time async slow worker disabled; returned slow domains to synchronous/pipelined stepping."
                    .to_string(),
            );
        }
        return;
    }
    if async_slow.is_some() || (b.cfd.is_none() && b.sph.is_none()) {
        return;
    }
    let elig = crate::realtime_async::AsyncSlowEligibility::assess_built(b, proj);
    if !elig.eligible {
        emit_diag(format!("Real-time async slow worker skipped: {}", elig.summary));
        return;
    }
    match crate::realtime_async::AsyncSlowCoordinator::try_attach(b, proj, dt) {
        Ok(Some(coord)) => {
            coord.set_paused(paused);
            emit_diag(format!(
                "Real-time async slow worker active (omp-rt-slow): {}",
                coord.eligibility().summary
            ));
            *async_slow = Some(coord);
        }
        Ok(None) => {}
        Err(e) => {
            emit_diag(format!("Real-time async slow worker fallback ({e})"));
        }
    }
}

fn rt_record_sample(
    b: &mut Built,
    async_slow: Option<&mut crate::realtime_async::AsyncSlowCoordinator>,
    selected: Option<&[usize]>,
) -> Vec<f64> {
    if let Some(coord) = async_slow {
        let (cfd_out, sph_out, conv) = coord.latest_outputs();
        b.record_sample_with_slow_overrides(selected, cfd_out, sph_out, Some(conv))
    } else {
        crate::run::record_sample_selected(b, selected)
    }
}

fn realtime_worker(
    project: Project,
    case: usize,
    cmd_rx: Receiver<RtCmd>,
    evt_tx: Sender<RtEvent>,
    mailbox: Option<Arc<Mutex<Option<Box<RtFrame>>>>>,
    cancel: Arc<AtomicBool>,
    wake: Box<dyn Fn() + Send>,
) {
    let send = |evt: RtEvent| {
        let _ = evt_tx.send(evt);
        wake();
    };
    let publish_frame = |mut frame: Box<RtFrame>| {
        if let Some(slot) = &mailbox {
            let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            // Preserve incremental deformable-terrain deltas if an unread frame is overwritten.
            if let Some(prev) = guard.as_ref()
                && prev.snap.soil.iter().any(|v| !v.is_empty())
            {
                RecBuffer::merge_soil_under(&prev.snap.soil, &mut frame.snap.soil);
            }
            *guard = Some(frame);
            drop(guard);
            wake();
        } else {
            let _ = evt_tx.send(RtEvent::Frame(frame));
            wake();
        }
    };

    let flat_proj = match crate::subassembly::flatten_for_run(&project) {
        Ok(Some(flat)) => flat,
        Ok(None) => project,
        Err(e) => {
            send(RtEvent::Error(format!("subassembly error: {e}")));
            return;
        }
    };
    let proj = flat_proj.resolve_choice_params(case).into_owned();
    if proj.study.kind != StudyKind::Transient {
        send(RtEvent::Error(format!(
            "Real-time mode requires a Transient study (current study is '{}').",
            proj.study.kind.name()
        )));
        return;
    }

    let mut fast_profile = true;
    let mut async_slow_enabled = fast_profile;
    let mut async_slow: Option<crate::realtime_async::AsyncSlowCoordinator> = None;

    let mut log_lines: Vec<String> = Vec::new();
    let (mut b, init, orig_fns) = match crate::cfd::link::with_rt_fast_mode(fast_profile, || {
        build_and_init(&proj, case, &cancel, &mut log_lines, &mut |l| {
            let _ = evt_tx.send(RtEvent::Log(l));
            wake();
        })
    }) {
        Ok(triple) => triple,
        Err(e) => {
            send(RtEvent::Error(e));
            return;
        }
    };

    let mut initial_state = RtInitialState::capture(&mut b);
    b.apply_rt_fast_profile();
    b.set_rt_vi_cap(RT_FAST_VI_CAP);

    let dt = init.dt;
    let default_speed = init.default_speed;
    let mut saved_init = init.clone();
    let mut cstates: Vec<ControlState> = b
        .live_controls
        .iter()
        .zip(orig_fns)
        .map(|(c, orig_fn)| ControlState {
            manual: false,
            initial: c.initial,
            target_val: c.initial,
            current: c.initial,
            last_deriv: 0.0,
            is_position: c.is_position,
            target: c.target.clone(),
            orig_fn,
            ever_overridden: false,
        })
        .collect();
    let mut vstates: Vec<VehicleTrackState> = (0..b.live_vehicles.len())
        .map(|_| VehicleTrackState::default())
        .collect();

    send(RtEvent::Ready(Box::new(init)));

    let mut recording = false;
    let mut snap_mask = SnapshotMask::MINIMAL_RT;
    let mut watched_channels: Option<Vec<usize>> = None;

    // Initial frame at t = 0
    let mut cmag = b
        .circuit
        .as_ref()
        .map(|rt| crate::circuit::link::CircuitMagRecorder::new(&proj, rt, case));
    let mut crec = b
        .circuit
        .as_ref()
        .map(|rt| crate::circuit::viz::Recorder::new(&proj, rt, case));
    let _ = crate::control::sample(&mut b, 0.0);
    b.flush_deferred_outputs();
    let init_sample = crate::run::record_sample(&mut b);
    let init_snap = crate::run::snapshot_masked(&mut b, 0.0, snap_mask);
    let init_veh = read_vehicle_telemetry(&mut b, &mut vstates, 0.0);
    let mut rec = RecBuffer::new(b.channels.len());
    let has_any_mag = b.mag.is_some() || cmag.as_ref().is_some_and(|c| c.has_devices());
    let (mag_2d_frames, mag_3d_frames, mag_devices, mag_telemetry) = if has_any_mag {
        capture_live_mag(&b, cmag.as_ref(), 0.0)
    } else {
        (Vec::new(), Vec::new(), None, None)
    };
    publish_frame(Box::new(RtFrame {
        sim_time: 0.0,
        wall_time: 0.0,
        rtf: default_speed,
        target_speed: default_speed,
        step_ms: 0.0,
        fps: 60.0,
        snap: init_snap,
        sample: init_sample,
        vehicles: init_veh,
        paused: false,
        slow_warning: false,
        mag_2d_frames,
        mag_3d_frames,
        mag_devices,
        mag_telemetry,
    }));

    let mut paused = false;
    let mut pause_frame_sent = false;
    let mut target_speed = default_speed;
    let mut sim_time = 0.0f64;
    let mut wall_start = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_emit = Instant::now();
    let mut last_rec_wall: Option<Instant> = None;
    let mut sim_accum = 0.0f64;
    let mut wall_since_step = 0.0f64;
    let mut frame_steps_done = 0usize;
    let mut frame_step_wall = 0.0f64;
    let mut ema_rtf = target_speed;
    let mut ema_step_ms = 0.0f64;
    let mut ema_fps = 60.0f64;
    let mut slow_since: Option<Instant> = None;

    sync_async_slow_worker(
        &mut b,
        &proj,
        dt,
        async_slow_enabled,
        paused,
        &cstates,
        &mut async_slow,
        &evt_tx,
        &mut log_lines,
        &*wake,
    );

    loop {
        if cancel.load(Ordering::Relaxed) {
            reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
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
                        if manual {
                            cs.ever_overridden = true;
                        }
                        if !manual {
                            cs.last_deriv = 0.0;
                            apply_live_control(&mut b, &cs.target, false, 0.0, 0.0);
                            if cs.ever_overridden
                                && let (ControlTarget::Mag { comp, key }, Some(f)) = (&cs.target, &cs.orig_fn)
                                && let Some(m) = b.mag.as_mut()
                            {
                                m.set_input(comp, key, f.eval(sim_time));
                            }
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
                        if let Some(coord) = async_slow.as_ref() {
                            coord.set_paused(paused);
                        }
                    }
                    sim_accum = 0.0;
                    wall_since_step = 0.0;
                    frame_steps_done = 0;
                    frame_step_wall = 0.0;
                    if paused {
                        slow_since = None;
                    }
                    last_tick = Instant::now();
                }
                Ok(RtCmd::SetSpeed(s)) => {
                    target_speed = s.clamp(1e-12, 1e6);
                    ema_rtf = target_speed;
                    slow_since = None;
                }
                Ok(RtCmd::SetRecording(on)) => {
                    if on && !recording {
                        last_rec_wall = None;
                    }
                    recording = on;
                }
                Ok(RtCmd::SetSnapshotMask(mask)) => {
                    snap_mask = mask;
                }
                Ok(RtCmd::SetWatchedChannels(mut channels)) => {
                    channels.sort_unstable();
                    channels.dedup();
                    watched_channels = Some(channels);
                }
                Ok(RtCmd::SetFastProfile(enabled)) => {
                    if enabled != fast_profile {
                        fast_profile = enabled;
                        if fast_profile {
                            b.apply_rt_fast_profile();
                            b.set_rt_vi_cap(RT_FAST_VI_CAP);
                            async_slow_enabled = true;
                            sync_async_slow_worker(
                                &mut b,
                                &proj,
                                dt,
                                async_slow_enabled,
                                paused,
                                &cstates,
                                &mut async_slow,
                                &evt_tx,
                                &mut log_lines,
                                &*wake,
                            );
                        } else {
                            async_slow_enabled = false;
                            sync_async_slow_worker(
                                &mut b,
                                &proj,
                                dt,
                                async_slow_enabled,
                                paused,
                                &cstates,
                                &mut async_slow,
                                &evt_tx,
                                &mut log_lines,
                                &*wake,
                            );
                            b.set_rt_vi_cap(0);
                            crate::run::apply_study_settings(&mut b, &proj, Some(&cancel), &mut |_| {});
                            if let Some(cfd) = b.cfd.as_mut() {
                                cfd.set_rt_fast_mode(false);
                            }
                        }
                    }
                }
                Ok(RtCmd::SetAsyncSlowWorkers(enabled)) => {
                    if enabled != async_slow_enabled {
                        async_slow_enabled = enabled;
                        sync_async_slow_worker(
                            &mut b,
                            &proj,
                            dt,
                            async_slow_enabled,
                            paused,
                            &cstates,
                            &mut async_slow,
                            &evt_tx,
                            &mut log_lines,
                            &*wake,
                        );
                    }
                }
                Ok(RtCmd::Reset) => {
                    do_reset = true;
                }
                Ok(RtCmd::Stop { save_to_results }) => {
                    reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
                    let out = if save_to_results {
                        if rec.time.is_empty() {
                            // Recording was off; capture the final state so "Stop & Save Results" still yields a valid CaseResult.
                            b.flush_deferred_outputs();
                            let sample = crate::run::record_sample(&mut b);
                            let snap = crate::run::snapshot(&mut b, sim_time);
                            let flow_frame = b.gas.as_ref().map(|g| g.net.flow_frame());
                            let energy_sample = b.sim.energy();
                            let (pushed, compacted) = rec.push(sim_time, &sample, &snap, flow_frame, energy_sample);
                            if compacted {
                                crec = None;
                            } else if pushed && let (Some(cr), Some(rt)) = (crec.as_mut(), b.circuit.as_ref()) {
                                cr.sample(rt);
                            }
                            if let Some(m) = b.mag.as_mut() {
                                m.collect_viz_frame(sim_time);
                            }
                            if let (Some(cm), Some(rt)) = (cmag.as_mut(), b.circuit.as_ref()) {
                                cm.sample(rt, sim_time, None);
                            }
                        }
                        let RecBuffer {
                            time,
                            data,
                            frames,
                            flow_frames,
                            energy,
                            ..
                        } = rec;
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
                        res.time = time;
                        res.data = data;
                        res.frames = frames;
                        res.flow_frames = flow_frames;
                        res.visuals = b.visuals.clone();
                        res.arrows = b.arrows.clone();
                        res.vehicles = b.vehicle_viz.clone();
                        res.flow = b.gas.as_ref().map(|g| g.layout.clone());
                        res.size = b.size;
                        res.wall_time = wall_start.elapsed().as_secs_f64();
                        res.n_coords = b.sim.num_coords().unwrap_or((0, 0, 0));
                        res.log = log_lines;
                        if let Some(cr) = crec {
                            let cv = cr.finish();
                            if cv.frames.len() == res.time.len() {
                                res.circ = Some(cv);
                            }
                        }
                        let (mv, mv3) = b
                            .mag
                            .as_ref()
                            .map(|m| m.finish_viz())
                            .unwrap_or((None, None));
                        let cm_fin = cmag.and_then(|c| c.finish());
                        res.mag = crate::mag::viz::merge_mag_viz(mv, cm_fin);
                        res.mag_3d = mv3;
                        res.mech = crate::mechviz::build(&proj, &res, &energy);
                        res.therm = crate::thermviz::build(&proj, &res);
                        if let Some(m) = &b.mag {
                            m.metrics(&mut res.metrics);
                        }
                        if let Some(rt) = &b.circuit {
                            rt.metrics(&mut res.metrics);
                        }
                        if let Some(th) = &b.thermal {
                            th.metrics(&mut res.metrics);
                        }
                        if let Some(g) = &b.gas {
                            g.net.metrics(&mut res.metrics);
                        }
                        if let Some(r) = &b.refrig {
                            r.metrics(&mut res.metrics);
                        }
                        if let Some(c) = &b.cfd {
                            c.metrics(&mut res.metrics);
                        }
                        if let Some(s) = &b.sph {
                            s.metrics(&mut res.metrics);
                        }
                        if let Some(v) = &b.valvetrain {
                            v.metrics(&mut res.metrics);
                        }
                        Some(Box::new(res))
                    } else {
                        None
                    };
                    send(RtEvent::Stopped(out));
                    return;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
                    send(RtEvent::Stopped(None));
                    return;
                }
            }
        }

        if do_reset {
            reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
            let restored_in_place = b.reset_in_place().unwrap_or(false)
                || initial_state
                    .as_ref()
                    .is_some_and(|st| st.try_restore(&mut b, &proj, &cstates));
            if restored_in_place {
                if fast_profile {
                    b.apply_rt_fast_profile();
                    b.set_rt_vi_cap(RT_FAST_VI_CAP);
                } else if let Some(cfd) = b.cfd.as_mut() {
                    cfd.set_rt_fast_mode(false);
                }
                for cs in &mut cstates {
                    cs.manual = false;
                    cs.target_val = cs.initial;
                    cs.current = cs.initial;
                    cs.last_deriv = 0.0;
                    cs.ever_overridden = false;
                }
                for vs in &mut vstates {
                    *vs = VehicleTrackState::default();
                }
                send(RtEvent::Ready(Box::new(saved_init.clone())));
            } else {
                log_lines.clear();
                match crate::cfd::link::with_rt_fast_mode(fast_profile, || {
                    build_and_init(&proj, case, &cancel, &mut log_lines, &mut |l| {
                        let _ = evt_tx.send(RtEvent::Log(l));
                        wake();
                    })
                }) {
                    Ok((new_b, new_init, new_orig_fns)) => {
                        b = new_b;
                        initial_state = RtInitialState::capture(&mut b);
                        if fast_profile {
                            b.apply_rt_fast_profile();
                            b.set_rt_vi_cap(RT_FAST_VI_CAP);
                        } else if let Some(cfd) = b.cfd.as_mut() {
                            cfd.set_rt_fast_mode(false);
                        }
                        saved_init = new_init.clone();
                        cstates = b
                            .live_controls
                            .iter()
                            .zip(new_orig_fns)
                            .map(|(c, orig_fn)| ControlState {
                                manual: false,
                                initial: c.initial,
                                target_val: c.initial,
                                current: c.initial,
                                last_deriv: 0.0,
                                is_position: c.is_position,
                                target: c.target.clone(),
                                orig_fn,
                                ever_overridden: false,
                            })
                            .collect();
                        vstates = (0..b.live_vehicles.len())
                            .map(|_| VehicleTrackState::default())
                            .collect();
                        send(RtEvent::Ready(Box::new(new_init)));
                    }
                    Err(e) => {
                        send(RtEvent::Error(e));
                        return;
                    }
                }
            }
            sim_time = 0.0;
            sim_accum = 0.0;
            wall_since_step = 0.0;
            frame_steps_done = 0;
            frame_step_wall = 0.0;
            wall_start = Instant::now();
            last_tick = Instant::now();
            last_emit = Instant::now();
            last_rec_wall = None;
            ema_rtf = target_speed;
            ema_step_ms = 0.0;
            ema_fps = 60.0;
            slow_since = None;
            pause_frame_sent = paused;

            cmag = b
                .circuit
                .as_ref()
                .map(|rt| crate::circuit::link::CircuitMagRecorder::new(&proj, rt, case));
            crec = b
                .circuit
                .as_ref()
                .map(|rt| crate::circuit::viz::Recorder::new(&proj, rt, case));
            if let Some(m) = b.mag.as_mut() {
                m.clear_viz_frames();
            }
            let _ = crate::control::sample(&mut b, 0.0);
            b.flush_deferred_outputs();
            let sample = if recording {
                crate::run::record_sample(&mut b)
            } else {
                crate::run::record_sample_selected(&mut b, watched_channels.as_deref())
            };
            let snap = crate::run::snapshot_masked(
                &mut b,
                0.0,
                if recording { SnapshotMask::ALL } else { snap_mask },
            );
            let vehicles = read_vehicle_telemetry(&mut b, &mut vstates, 0.0);
            rec = RecBuffer::new(b.channels.len());
            if recording {
                let flow_frame = b.gas.as_ref().map(|g| g.net.flow_frame());
                let energy_sample = b.sim.energy();
                let (pushed, compacted) = rec.push(0.0, &sample, &snap, flow_frame, energy_sample);
                if compacted {
                    crec = None;
                } else if pushed && let (Some(cr), Some(rt)) = (crec.as_mut(), b.circuit.as_ref()) {
                    cr.sample(rt);
                }
                if let Some(m) = b.mag.as_mut() {
                    m.collect_viz_frame(0.0);
                    m.downsample_viz_frames(MAX_REC_FRAMES);
                }
                if let (Some(cm), Some(rt)) = (cmag.as_mut(), b.circuit.as_ref()) {
                    cm.sample(rt, 0.0, None);
                    cm.downsample(MAX_REC_FRAMES);
                }
                last_rec_wall = Some(Instant::now());
            }
            let has_mag_now = b.mag.is_some() || cmag.as_ref().is_some_and(|c| c.has_devices());
            let (mag_2d_frames, mag_3d_frames, mag_devices, mag_telemetry) = if snap_mask.mag || has_mag_now {
                capture_live_mag(&b, cmag.as_ref(), 0.0)
            } else {
                (Vec::new(), Vec::new(), None, None)
            };
            publish_frame(Box::new(RtFrame {
                sim_time: 0.0,
                wall_time: 0.0,
                rtf: if paused { 0.0 } else { target_speed },
                target_speed,
                step_ms: 0.0,
                fps: 60.0,
                snap,
                sample,
                vehicles,
                paused,
                slow_warning: false,
                mag_2d_frames,
                mag_3d_frames,
                mag_devices,
                mag_telemetry,
            }));
            sync_async_slow_worker(
                &mut b,
                &proj,
                dt,
                async_slow_enabled,
                paused,
                &cstates,
                &mut async_slow,
                &evt_tx,
                &mut log_lines,
                &*wake,
            );
            continue;
        }

        let tick_now = Instant::now();
        let wall_dt = tick_now.duration_since(last_tick).as_secs_f64();
        last_tick = tick_now;

        if paused {
            ema_rtf = 0.0;
            if !pause_frame_sent {
                pause_frame_sent = true;
                b.flush_deferred_outputs();
                let sample = rt_record_sample(
                    &mut b,
                    async_slow.as_mut(),
                    watched_channels.as_deref(),
                );
                let snap = crate::run::snapshot_masked(&mut b, sim_time, snap_mask);
                let vehicles = read_vehicle_telemetry(&mut b, &mut vstates, sim_time);
                let (mag_2d_frames, mag_3d_frames, mag_devices, mag_telemetry) = if snap_mask.mag {
                    capture_live_mag(&b, cmag.as_ref(), sim_time)
                } else {
                    (Vec::new(), Vec::new(), None, None)
                };
                publish_frame(Box::new(RtFrame {
                    sim_time,
                    wall_time: wall_start.elapsed().as_secs_f64(),
                    rtf: 0.0,
                    target_speed,
                    step_ms: ema_step_ms,
                    fps: ema_fps,
                    snap,
                    sample,
                    vehicles,
                    paused: true,
                    slow_warning: false,
                    mag_2d_frames,
                    mag_3d_frames,
                    mag_devices,
                    mag_telemetry,
                }));
                last_emit = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(16));
            continue;
        }

        wall_since_step += wall_dt;
        sim_accum = (sim_accum + wall_dt * target_speed).min((MAX_SIM_CATCHUP * target_speed).max(dt));
        let slew_alpha = 1.0 - (-dt / POSITION_SLEW_TAU).exp();
        let frame_deadline = last_emit + FRAME_INTERVAL;

        // Deadline-paced stepping loop: advance until we catch up to wall clock or hit the 60 Hz frame deadline.
        while sim_accum >= dt && (frame_steps_done == 0 || Instant::now() < frame_deadline) {
            if cancel.load(Ordering::Relaxed) {
                reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
                send(RtEvent::Stopped(None));
                return;
            }
            // Smoothly slew position/angle controls toward their target each step with consistent velocity derivative,
            // and replay original FnSpec waveforms for magnetics controls returned to Auto.
            let t_next = b.sim.time() + dt;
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
                } else if !cs.manual
                    && cs.ever_overridden
                    && let (ControlTarget::Mag { comp, key }, Some(f)) = (&cs.target, &cs.orig_fn)
                    && let Some(m) = b.mag.as_mut()
                {
                    m.set_input(comp, key, f.eval(t_next));
                }
            }
            if let Some(coord) = async_slow.as_mut() {
                let t_fast = b.sim.time();
                let (imp, _stab) = coord.exchange_fast_tick(t_fast, dt, |slot| {
                    fill_async_fast_live_controls(slot, &cstates);
                });
                if let Some(err) = imp.last_error.clone() {
                    reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
                    send(RtEvent::Error(err));
                    return;
                }
            }
            let t_step = Instant::now();
            let need_outputs = b.control.is_some();
            if let Err(e) = b.step_ex(dt, need_outputs) {
                reclaim_async_slow_worker(&mut b, &mut async_slow, &cstates);
                send(RtEvent::Error(e));
                return;
            }
            frame_step_wall += t_step.elapsed().as_secs_f64();
            sim_accum -= dt;
            frame_steps_done += 1;
        }
        sim_time = b.sim.time();

        let emit_elapsed = last_emit.elapsed();
        if emit_elapsed >= FRAME_INTERVAL {
            let emit_dt = emit_elapsed.as_secs_f64();
            if emit_dt > 1e-6 {
                let inst_fps = (1.0 / emit_dt).clamp(1.0, 240.0);
                ema_fps = 0.85 * ema_fps + 0.15 * inst_fps;
            }
            if frame_steps_done > 0 {
                let inst_step_ms = (frame_step_wall / frame_steps_done as f64) * 1000.0;
                ema_step_ms = if ema_step_ms == 0.0 {
                    inst_step_ms
                } else {
                    0.85 * ema_step_ms + 0.15 * inst_step_ms
                };
                if wall_since_step > 1e-6 {
                    let inst_rtf = (frame_steps_done as f64 * dt) / wall_since_step;
                    ema_rtf = 0.85 * ema_rtf + 0.15 * inst_rtf;
                    wall_since_step = 0.0;
                }
            }

            let now_emit = Instant::now();
            // Sustained slow-warning check (> 1.0 s below 85% of target speed while unpaused).
            let slow_warning = if ema_rtf < 0.85 * target_speed {
                let start = *slow_since.get_or_insert(now_emit);
                now_emit.duration_since(start).as_secs_f64() > 1.0
            } else {
                slow_since = None;
                false
            };

            if frame_steps_done > 0 {
                b.flush_deferred_outputs();
                let do_rec = recording && last_rec_wall.is_none_or(|t| t.elapsed() >= REC_MIN_INTERVAL);
                let sample = rt_record_sample(
                    &mut b,
                    async_slow.as_mut(),
                    if do_rec { None } else { watched_channels.as_deref() },
                );
                let snap = crate::run::snapshot_masked(
                    &mut b,
                    sim_time,
                    if do_rec { SnapshotMask::ALL } else { snap_mask },
                );
                let vehicles = read_vehicle_telemetry(&mut b, &mut vstates, sim_time);
                if do_rec {
                    let flow_frame = b.gas.as_ref().map(|g| g.net.flow_frame());
                    let energy_sample = b.sim.energy();
                    let (pushed, compacted) = rec.push(sim_time, &sample, &snap, flow_frame, energy_sample);
                    if compacted {
                        crec = None;
                    } else if pushed && let (Some(cr), Some(rt)) = (crec.as_mut(), b.circuit.as_ref()) {
                        cr.sample(rt);
                    }
                    if let Some(m) = b.mag.as_mut() {
                        m.collect_viz_frame(sim_time);
                        m.downsample_viz_frames(MAX_REC_FRAMES);
                    }
                    if let (Some(cm), Some(rt)) = (cmag.as_mut(), b.circuit.as_ref()) {
                        cm.sample(rt, sim_time, None);
                        cm.downsample(MAX_REC_FRAMES);
                    }
                    last_rec_wall = Some(now_emit);
                }
                let (mag_2d_frames, mag_3d_frames, mag_devices, mag_telemetry) = if snap_mask.mag {
                    capture_live_mag(&b, cmag.as_ref(), sim_time)
                } else {
                    (Vec::new(), Vec::new(), None, None)
                };
                publish_frame(Box::new(RtFrame {
                    sim_time,
                    wall_time: wall_start.elapsed().as_secs_f64(),
                    rtf: ema_rtf,
                    target_speed,
                    step_ms: ema_step_ms,
                    fps: ema_fps,
                    snap,
                    sample,
                    vehicles,
                    paused: false,
                    slow_warning,
                    mag_2d_frames,
                    mag_3d_frames,
                    mag_devices,
                    mag_telemetry,
                }));
                frame_steps_done = 0;
                frame_step_wall = 0.0;
            }
            last_emit = Instant::now();
        } else if sim_accum < dt {
            // Ahead of real-time: sleep short of the next step/frame deadline, then yield for the final <= 1 ms
            // to eliminate OS timer slack (macOS/Windows sleep granularity).
            let step_wait = Duration::from_secs_f64(((dt - sim_accum) / target_speed.max(1e-12)).clamp(0.0, 0.02));
            let emit_wait = frame_deadline.saturating_duration_since(Instant::now());
            let rem = step_wait.min(emit_wait);
            if rem > Duration::from_micros(1_500) {
                std::thread::sleep(rem - Duration::from_millis(1));
            } else if rem > Duration::ZERO {
                std::thread::yield_now();
            }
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
        let (mut b, init, _) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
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
        let (mut b, init, _) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();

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
            "mag_mmf",
            "mag_winding",
            "vt_cam",
            "vt_actuator",
            "cfd_domain",
            "cfd_rotor",
            "cfd_inlet",
        ] {
            assert!(is_controllable_kind(kind), "expected {kind} to be classified as controllable");
        }
    }

    #[test]
    fn non_mechanical_domains_are_supported_and_unsupported_studies_rejected() {
        let demos = crate::demos::demos();
        let build = |id: &str| {
            (demos
                .iter()
                .find(|d| d.id == id)
                .unwrap_or_else(|| panic!("demo '{id}' missing"))
                .build)()
        };

        // Pure non-mechanical transient domains should all be supported at Low risk with live controls.
        for id in [
            "el_rc_step",
            "th_room_thermostat",
            "gas_blowdown",
            "ref_heat_pump_pid",
            "mag_c_core_reluctance",
        ] {
            let proj = build(id);
            let a = assess_realtime(&proj, 0);
            assert_eq!(a.risk, RtRisk::Low, "{id} should be Low risk, got {:?}: {:?}", a.risk, a.warnings);
            assert!(a.has_controls, "{id} should expose interactive live controls");
        }

        // Coupled mechanics + thermal + PID demo is supported (Moderate risk due to multiphysics co-simulation) with live controls.
        let coupled_ctl = assess_realtime(&build("ctl_pump_flow_cooling"), 0);
        assert_eq!(coupled_ctl.risk, RtRisk::Moderate, "ctl_pump_flow_cooling should be Moderate risk, got {:?}", coupled_ctl.risk);
        assert!(coupled_ctl.has_controls, "ctl_pump_flow_cooling should expose interactive live controls");

        // Non-transient studies and chemistry-only studies must remain Unsupported.
        for id in [
            "el_bjt_diff_pair",
            "mag_helmholtz_3d",
            "gas_muffler_tl",
            "chem_ignition_arrhenius",
        ] {
            let proj = build(id);
            let a = assess_realtime(&proj, 0);
            assert_eq!(a.risk, RtRisk::Unsupported, "{id} should be Unsupported, got {:?}", a.risk);
        }
    }

    #[test]
    fn pure_circuit_realtime_steps_and_tracks_live_voltage_override() {
        let proj = (crate::demos::demos()
            .into_iter()
            .find(|d| d.id == "el_rc_step")
            .expect("el_rc_step demo missing")
            .build)();
        let cancel = AtomicBool::new(false);
        let mut logs = Vec::new();
        let (mut b, init, _) = build_and_init(&proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
        assert!(!init.has_3d, "pure RC circuit should have no 3D mechanical visuals");
        assert!(init.domains.iter().any(|d| d == "Electrical"));
        assert!(init.default_speed < 1.0, "fast RC circuit should start scaled below 1x, got {}", init.default_speed);

        let v1_ctrl = init
            .controls
            .iter()
            .find(|c| c.comp_name == "V1" && matches!(c.target, ControlTarget::CircuitSource { .. }))
            .expect("V1 voltage source control missing");
        let vc_idx = init
            .channels
            .iter()
            .position(|(comp, name, _)| comp == "C1" && name == "voltage")
            .expect("C1 voltage channel missing");

        // Override V1 to 10 V and step 3*tau = 3 ms (300 steps at dt = 10 us): v_C -> 10*(1 - e^-3) ≈ 9.50 V
        apply_live_control(&mut b, &v1_ctrl.target, true, 10.0, 0.0);
        for _ in 0..300 {
            b.step(init.dt).unwrap();
        }
        let s1 = crate::run::record_sample(&mut b);
        assert!(s1[vc_idx] > 9.0 && s1[vc_idx] < 10.0, "C1 should charge toward 10 V live override, got {}", s1[vc_idx]);

        // Override V1 to 0 V and step 2*tau = 2 ms: C1 should discharge toward 0 V (~1.3 V)
        apply_live_control(&mut b, &v1_ctrl.target, true, 0.0, 0.0);
        for _ in 0..200 {
            b.step(init.dt).unwrap();
        }
        let s2 = crate::run::record_sample(&mut b);
        assert!(s2[vc_idx] < 2.0, "C1 should discharge when V1 is overridden to 0 V, got {}", s2[vc_idx]);
    }

    #[test]
    fn pure_gas_and_magnetics_realtime_step_cleanly() {
        let demos = crate::demos::demos();
        let build = |id: &str| (demos.iter().find(|d| d.id == id).expect(id).build)();
        let cancel = AtomicBool::new(false);

        // Gas blowdown: closing the orifice live should keep tank pressure higher than open discharge
        let gas_proj = build("gas_blowdown");
        let mut logs = Vec::new();
        let (mut b, init, _) = build_and_init(&gas_proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
        assert!(!init.has_3d);
        let ori_ctrl = init
            .controls
            .iter()
            .find(|c| c.comp_name == "Orifice" && matches!(c.target, ControlTarget::Gas { .. }))
            .expect("Orifice opening control missing");
        let p_idx = init
            .channels
            .iter()
            .position(|(comp, name, _)| comp == "Tank" && name == "pressure")
            .expect("Tank pressure channel missing");
        apply_live_control(&mut b, &ori_ctrl.target, true, 0.0, 0.0);
        for _ in 0..40 {
            b.step(init.dt).unwrap();
        }
        let p_closed = crate::run::record_sample(&mut b)[p_idx];
        assert!(p_closed > 9.9e5, "closed orifice should hold tank near 10 bar, got {p_closed} Pa");

        // 0D Magnetics C-core reluctance network: steps cleanly with Electrical + Magnetics domains
        let mag_proj = build("mag_c_core_reluctance");
        logs.clear();
        let (mut bm, minit, _) = build_and_init(&mag_proj, 0, &cancel, &mut logs, &mut |_| {}).unwrap();
        assert!(!minit.has_3d);
        assert!(minit.domains.iter().any(|d| d == "Magnetics"));
        for _ in 0..20 {
            bm.step(minit.dt).unwrap();
        }
        assert!(bm.sim.time() > 0.0);
    }
}

//! Typed domain runtime trait, slot-indexed [`DomainStore`], and declarative Wave A / Wave B
//! co-simulation schedule ([`DEFAULT_COSIM_SCHEDULE`]).
//!
//! # Architecture & Determinism Invariants
//!
//! * **Schedule is explicit data, never registration order.** Execution order across Wave A
//!   pre-gather, sequential Wave A peers, Wave A scatter barriers, Chrono mechanics macro/substep
//!   hooks, Wave B join barriers, Sadjina power-bond residual accumulation, snapshot entity
//!   concatenation, and in-place resets is specified by [`CosimSchedule`] (`DEFAULT_COSIM_SCHEDULE`).
//! * **Zero-lock parallel extraction.** [`DomainStore`] stores each active domain in a dense
//!   fixed-slot array indexed by [`DomainId`]. Parallel workers temporarily [`DomainStore::take`]
//!   their slot and execute pure-Rust [`DomainRuntime::step_isolated`] without access to `Sim` or
//!   `DomainStore`, then return ownership via [`DomainStore::put`] before deterministic scatter.
//! * **Bit-identical stepping.** Migrating a domain from an ad-hoc `Option<...Rt>` field on
//!   [`crate::assemble::Built`] into `Built::domains` preserves exact call order, substepping
//!   clamps, and floating-point reduction sequence (0 ULP drift).

use std::any::Any;
use std::fmt;

use crate::aero::AeroRt;
use crate::assemble::{EvalCache, MultiRateState, SolverConvSnap};
use crate::cfd::link::CfdRt;
use crate::chrono::Sim;
use crate::circuit::link::Runtime as CircuitRt;
use crate::control::CtlRt;
use crate::cosim::MultiRateSchedule;
use crate::gas::link::GasRt;
use crate::hyd::link::HydRt;
use crate::hydro::link::HydroRt;
use crate::hydroelastic::link::HydroelasticRt;
use crate::mag::link::MagRuntime;
use crate::model::PhysicsSteps;
use crate::mpm::link::MpmRt;
use crate::realtime::ControlTarget;
use crate::refrig::link::RefRt;
use crate::result::Snapshot;
pub use crate::rom::couple::RomRt;
use crate::run::{CaseResult, SnapshotMask};
use crate::sensors::link::SensorRt;
use crate::sph::link::SphRt;
use crate::tendon::link::TendonRt;
use crate::thermal_net::Runtime as ThermalRt;
use crate::valvetrain::link::VtRt;
use crate::vbd::link::VbdRt;

/// Dense canonical identifier for every co-simulated physics domain slot on [`crate::assemble::Built`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DomainId {
    Control = 0,
    Circuit = 1,
    Mag = 2,
    Valvetrain = 3,
    Gas = 4,
    Cfd = 5,
    Sph = 6,
    Mpm = 7,
    Refrig = 8,
    Hyd = 9,
    Rom = 10,
    Thermal = 11,
    Vbd = 12,
    Tendon = 13,
    Hydroelastic = 14,
    Hydro = 15,
    Sensors = 16,
    Aero = 17,
}

impl DomainId {
    /// Total number of registered domain slots.
    pub const COUNT: usize = 18;

    /// Canonical dense array of all domain IDs, ordered by discriminant `0..COUNT`.
    pub const ALL: [DomainId; Self::COUNT] = [
        Self::Control,
        Self::Circuit,
        Self::Mag,
        Self::Valvetrain,
        Self::Gas,
        Self::Cfd,
        Self::Sph,
        Self::Mpm,
        Self::Refrig,
        Self::Hyd,
        Self::Rom,
        Self::Thermal,
        Self::Vbd,
        Self::Tendon,
        Self::Hydroelastic,
        Self::Hydro,
        Self::Sensors,
        Self::Aero,
    ];

    /// Stable lowercase domain identifier used in diagnostics and schedule checks.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Circuit => "circuit",
            Self::Mag => "mag",
            Self::Valvetrain => "valvetrain",
            Self::Gas => "gas",
            Self::Cfd => "cfd",
            Self::Sph => "sph",
            Self::Mpm => "mpm",
            Self::Refrig => "refrig",
            Self::Hyd => "hyd",
            Self::Rom => "rom",
            Self::Thermal => "thermal",
            Self::Vbd => "vbd",
            Self::Tendon => "tendon",
            Self::Hydroelastic => "hydroelastic",
            Self::Hydro => "hydro",
            Self::Sensors => "sensors",
            Self::Aero => "aero",
        }
    }
}

/// Causal stages of one outer co-simulation macro step `[t0, t0 + dt]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageId {
    /// Initial checkpoint capture at `t0 == 0` (interactive only) and probe-reader demand check.
    PreStepBookkeeping,
    /// Multi-rate coarse-only supervisory controllers (`Control`), output flush, ZOH order-drop triggers.
    ControlPreStep,
    /// Main-thread pre-gather on `&mut Sim` + `&DomainStore` before Wave A pool spawn (`Sph`, `Gas`, `Circuit`).
    WaveAPreGather,
    /// Disjoint parallel Wave A worker slots (`Sph`, `Gas`, `Circuit`) concurrent with ordered sequential peers
    /// (`Circuit` -> `Mag` -> `Valvetrain+Gas` -> `Cfd` -> `Sph` -> `Mpm` -> `Refrig` -> `Hyd`).
    WaveAExecute,
    /// Deterministic main-thread Wave A join & scatter barrier (`Circuit` -> `Gas` -> `Sph`), then error propagation.
    WaveAScatterBarrier,
    /// Pre-Wave-B ROM input coupling (`Rom::before` -> `Thermal` heat & `Sim` torque).
    PreWaveBRom,
    /// Pre-Wave-B thermal boundary/loss snapshot (`Thermal::prepare_wave_b`, unconditional when Thermal is present).
    PreWaveBThermalPrep,
    /// Wave B execution: parallel [`CircuitJacobi` || `ThermalIsolated` || `ChronoCore`], sequential
    /// `ChronoCore`, or `CfdStrongCoupled` when strongly coupled.
    WaveBExecute,
    /// Deterministic Wave B barrier: `wb_Circuit` scatter -> restore `Circuit`/`Thermal` -> error checks ->
    /// `AsyncCfdFinish` -> `Thermal` -> `MagPullThermal` -> `CircuitPostThermal` -> `RomPostWaveB`.
    WaveBJoinAndBarrier,
    /// Sadjina power-bond residual accumulation (`cfd` -> `thermal` -> `motor_bonds`), `thermostat` guard margin,
    /// and ZOH order-drop arming.
    PostStepAudit,
}

/// Parallel worker extraction mode for a [`StageAction`] entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelEligibility {
    Never,
    /// Wave A extraction predicate (checked dynamically from schedule state).
    WaveAExtractable,
    /// Wave B parallel Jacobi `Circuit` (`rt_jacobi_circuit` + power-bond guard + no mag/hyd-circuit/strong/observer).
    WaveBJacobiCircuit,
    /// Wave B parallel `Thermal::solve_isolated` (`!pure`, `surfs.is_empty()` or RT power-bond gated).
    WaveBIsolatedThermal,
    /// Wave A asynchronous pipelined `Cfd` (`begin_async_step_with_thermal` ... `finish_async_step_with_thermal`).
    WaveAAsyncPipeline,
}

/// One ordered action inside a multi-domain co-simulation stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageAction {
    pub stage: StageId,
    pub domain: DomainId,
    pub parallel: ParallelEligibility,
    /// Explicit tie-breaking order key inside `stage`; never inferred from registration order.
    pub seq_order: u8,
}

/// Static declarative co-simulation table (single source of truth for step, reset, and snapshot ordering).
pub struct CosimSchedule {
    /// Pre-step supervisory controller order (`ControlPreStep`).
    pub control_pre_order: &'static [DomainId],
    /// Main-thread Wave A pre-gather order before Rayon spawn (`[Sph, Gas, Circuit]`).
    pub wave_a_gather_order: &'static [DomainId],
    /// Main-thread sequential Wave A peer order (`[Circuit, Mag, Gas, Cfd, Sph, Mpm, Refrig, Hyd]`;
    /// `Valvetrain` runs interleaved per `gas_sched` substep inside `Gas`).
    pub wave_a_seq_order: &'static [DomainId],
    /// Main-thread Wave A deterministic scatter barrier order (`[Circuit, Gas, Sph]`).
    pub wave_a_scatter_order: &'static [DomainId],
    /// Pre-Wave-B synchronous preparation order (`[Rom, Thermal]`).
    pub pre_wave_b_order: &'static [DomainId],
    /// Executed once per macro step BEFORE Chrono substep loop (`[Vbd]`).
    pub chrono_macro_pre_order: &'static [DomainId],
    /// Executed before each Chrono substep `h` (`[Cfd (k > 0), Tendon, Hydroelastic, Hydro (owns sim.step)]`).
    pub chrono_substep_pre_order: &'static [DomainId],
    /// Executed once per macro step AFTER Chrono substep loop (`[Sensors, Tendon, Hydroelastic, Vbd]`).
    pub chrono_macro_post_order: &'static [DomainId],
    /// Executed once before strong-FSI `cfd_coupled_step` sub-iterations (`[Tendon, Hydroelastic, Vbd]`).
    pub cfd_coupled_pre_order: &'static [DomainId],
    /// Executed once after strong-FSI `cfd_coupled_step` sub-iterations (`[Tendon, Hydroelastic, Vbd]`).
    pub cfd_coupled_post_order: &'static [DomainId],
    /// Explicit ordered actions for the Wave B post-join barrier.
    pub wave_b_join_order: &'static [StageAction],
    /// Exact left-to-right Sadjina power-bond residual summation order (`[Cfd, Thermal, Circuit]`).
    pub power_bond_order: &'static [DomainId],
    /// Exact `Snapshot::mp` append order after `Built::mp_solids` (`[Vbd, Tendon]`).
    pub snapshot_mp_order: &'static [DomainId],
    /// Exact `Snapshot::contacts` append order after `sim.contacts(...)` (`[Hydroelastic]`).
    pub snapshot_contacts_order: &'static [DomainId],
    /// Exact `Snapshot::particles` append order after `Built::clouds` (`[Mpm]`).
    pub snapshot_particle_order: &'static [DomainId],
    /// Exact `Snapshot::scalars` populate order (`[Valvetrain]`).
    pub snapshot_scalars_order: &'static [DomainId],
    /// Explicit in-place reset order for `ResetCapability::InPlaceMutate` domains (`[Sensors, Tendon, Hydroelastic, Control]`).
    pub reset_in_place_order: &'static [DomainId],
}

/// Canonical OpenMultiPhysics co-simulation schedule matching `cosim.rs` bit-for-bit.
pub const DEFAULT_COSIM_SCHEDULE: CosimSchedule = CosimSchedule {
    control_pre_order: &[DomainId::Control],
    wave_a_gather_order: &[DomainId::Sph, DomainId::Gas, DomainId::Circuit],
    wave_a_seq_order: &[
        DomainId::Circuit,
        DomainId::Mag,
        // Valvetrain + Gas share the `gas_sched` substep loop via interleaved coupling.
        DomainId::Gas,
        DomainId::Cfd,
        DomainId::Sph,
        DomainId::Mpm,
        DomainId::Refrig,
        DomainId::Hyd,
    ],
    wave_a_scatter_order: &[DomainId::Circuit, DomainId::Gas, DomainId::Sph],
    pre_wave_b_order: &[DomainId::Rom, DomainId::Thermal],
    chrono_macro_pre_order: &[DomainId::Vbd],
    chrono_substep_pre_order: &[
        DomainId::Cfd, // k > 0 cloud drag refresh
        DomainId::Tendon,
        DomainId::Hydroelastic,
        DomainId::Aero,
        DomainId::Hydro, // if present, executes tdpf_step instead of sim.step
    ],
    chrono_macro_post_order: &[
        DomainId::Sensors,
        DomainId::Tendon,
        DomainId::Hydroelastic,
        DomainId::Vbd,
        DomainId::Aero,
    ],
    cfd_coupled_pre_order: &[DomainId::Tendon, DomainId::Hydroelastic, DomainId::Vbd, DomainId::Aero],
    cfd_coupled_post_order: &[DomainId::Tendon, DomainId::Hydroelastic, DomainId::Vbd, DomainId::Aero],
    wave_b_join_order: &[
        StageAction {
            stage: StageId::WaveBJoinAndBarrier,
            domain: DomainId::Circuit,
            parallel: ParallelEligibility::WaveBJacobiCircuit,
            seq_order: 1,
        },
        StageAction {
            stage: StageId::WaveBJoinAndBarrier,
            domain: DomainId::Cfd,
            parallel: ParallelEligibility::WaveAAsyncPipeline,
            seq_order: 2,
        },
        StageAction {
            stage: StageId::WaveBJoinAndBarrier,
            domain: DomainId::Thermal,
            parallel: ParallelEligibility::WaveBIsolatedThermal,
            seq_order: 3,
        },
        StageAction {
            stage: StageId::WaveBJoinAndBarrier,
            domain: DomainId::Mag,
            parallel: ParallelEligibility::Never,
            seq_order: 4,
        },
        StageAction {
            stage: StageId::WaveBJoinAndBarrier,
            domain: DomainId::Circuit,
            parallel: ParallelEligibility::Never,
            seq_order: 5,
        },
        StageAction {
            stage: StageId::WaveBJoinAndBarrier,
            domain: DomainId::Rom,
            parallel: ParallelEligibility::Never,
            seq_order: 6,
        },
    ],
    power_bond_order: &[DomainId::Cfd, DomainId::Thermal, DomainId::Circuit],
    snapshot_mp_order: &[DomainId::Vbd, DomainId::Tendon],
    snapshot_contacts_order: &[DomainId::Hydroelastic],
    snapshot_particle_order: &[DomainId::Mpm],
    snapshot_scalars_order: &[DomainId::Valvetrain],
    reset_in_place_order: &[DomainId::Sensors, DomainId::Tendon, DomainId::Hydroelastic, DomainId::Aero, DomainId::Control],
};

/// Shared per-step diagnostics and cross-domain latches carried through `Built::step_inner`.
#[derive(Default, Debug)]
pub struct StepBusLatches {
    pub motor_bonds_j: f64,
    pub step_event: bool,
    pub async_cfd_pending: Option<(f64, f64)>,
    pub log: Vec<String>,
}

/// Borrowed flat-output slices for the 8 `EvalCache` domains.
#[derive(Clone, Copy, Debug)]
pub struct DomainSlices<'a> {
    pub circuit: &'a [f64],
    pub thermal: &'a [f64],
    pub gas: &'a [f64],
    pub cfd: &'a [f64],
    pub sph: &'a [f64],
    pub refrig: &'a [f64],
    pub hyd: &'a [f64],
    pub mag: &'a [f64],
}

/// Typed peer accessor wrapping `&mut DomainStore` (with the currently active domain already `.take()`n).
pub struct CouplingBus<'a> {
    pub store: &'a mut DomainStore,
    pub substeps: &'a PhysicsSteps,
    pub mr: &'a mut MultiRateState,
    pub latches: &'a mut StepBusLatches,
}

impl<'a> CouplingBus<'a> {
    #[inline]
    pub fn peer<T: DomainTyped>(&self) -> Option<&T> {
        self.store.get_typed::<T>()
    }

    #[inline]
    pub fn peer_mut<T: DomainTyped>(&mut self) -> Option<&mut T> {
        self.store.get_mut_typed::<T>()
    }

    /// Collects flat output slices for `EvalCache` across registered domains.
    pub fn build_eval_slices(&self) -> DomainSlices<'_> {
        DomainSlices {
            circuit: self.store.get(DomainId::Circuit).map_or(&[], |d| d.output_slice()),
            thermal: self.store.get(DomainId::Thermal).map_or(&[], |d| d.output_slice()),
            gas: self.store.get(DomainId::Gas).map_or(&[], |d| d.output_slice()),
            cfd: self.store.get(DomainId::Cfd).map_or(&[], |d| d.output_slice()),
            sph: self.store.get(DomainId::Sph).map_or(&[], |d| d.output_slice()),
            refrig: self.store.get(DomainId::Refrig).map_or(&[], |d| d.output_slice()),
            hyd: self.store.get(DomainId::Hyd).map_or(&[], |d| d.output_slice()),
            mag: self.store.get(DomainId::Mag).map_or(&[], |d| d.output_slice()),
        }
    }
}

/// Resolved cadence metadata passed to `step_coupled` / `prepare_gather` / `scatter_post`.
#[derive(Clone, Copy, Debug)]
pub struct StepWindow {
    pub t0: f64,
    pub macro_dt: f64,
    pub sub_t_start: f64,
    pub sub_dt: f64,
    pub sub_index: usize,
    pub sub_count: usize,
    pub need_outputs: bool,
    pub track_power_bond: bool,
}

/// Worker-thread-safe context: intentionally carries ZERO reference to `Sim` or `DomainStore`.
#[derive(Clone, Copy, Debug)]
pub struct IsolatedStepContext {
    pub t0: f64,
    pub dt: f64,
    pub need_outputs: bool,
    pub adaptive: bool,
    pub h_init: f64,
    pub rt_vi_cap: Option<usize>,
}

/// Outcomes returned from [`DomainRuntime::step_isolated`] so Wave B thermal statistics flow back cleanly.
#[derive(Clone, Copy, Debug, Default)]
pub struct IsolatedStepOutcome {
    pub sub_steps_taken: u64,
    pub min_h: f64,
    pub max_h: f64,
    pub h_cur: f64,
}

/// Main-thread sequential or scatter context (`step_coupled`, `scatter_post`, `pre_stage`).
pub struct StepContext<'a, 'b> {
    pub sim: &'a mut Sim,
    pub bus: &'b mut CouplingBus<'a>,
    pub window: StepWindow,
}

/// In-place `t = 0` reset capability reported by a [`DomainRuntime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetCapability {
    /// Forces full re-assembly on `CoSim::reset` / real-time restart.
    Unsupported,
    /// Domain resets deterministically from stored initial values via [`DomainRuntime::reset_in_place`].
    InPlaceMutate,
    /// Domain captures and restores an owned [`DomainResetState`] clone (e.g. lumped `Thermal`).
    SnapshotClone,
}

/// Owned `t = 0` snapshot state captured for [`ResetCapability::SnapshotClone`] domains.
pub trait DomainResetState: Send {
    fn as_any(&self) -> &dyn Any;
}

/// Static slot-ID association enabling O(1) typed lookups in [`DomainStore`].
pub trait DomainTyped: DomainRuntime + Sized + 'static {
    const DOMAIN_ID: DomainId;
}

/// Unified runtime lifecycle trait implemented by every co-simulated physics domain.
pub trait DomainRuntime: Send + Any {
    // --- Identity & Typed Downcast ---
    fn id(&self) -> DomainId;
    fn name(&self) -> &'static str;
    fn is_pure(&self) -> bool {
        false
    }
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_any(self: Box<Self>) -> Box<dyn Any>;

    // --- Scheduling, Multi-Rate & Stability Caps ---
    /// Returns `true` if this domain runs on a fixed Eulerian/Lagrangian grid (`cfd`, `sph`, `mpm`),
    /// forcing `hyd` to constant step `dt` in Wave A.
    fn has_fixed_grid(&self) -> bool {
        false
    }

    /// Optional explicit CFL/stability dt limit [s] respected by Chrono's `mech_dt` clamp
    /// (`tendon`, `hydroelastic`).
    fn max_stable_mech_dt(&self) -> Option<f64> {
        None
    }

    /// Returns `true` if this domain applies active external forces/wrenches onto Chrono mechanics,
    /// preventing adaptive mechanics hibernation while active (`tendon`, `hydroelastic`, `vbd`).
    fn applies_external_mech_load(&self) -> bool {
        false
    }

    /// Plans multi-rate substeps for Wave A / Control / Thermal domains.
    fn plan_cadence(
        &mut self,
        t0: f64,
        dt: f64,
        _steps: &PhysicsSteps,
        _mr: &mut MultiRateState,
        _mech_superstep: bool,
    ) -> MultiRateSchedule {
        MultiRateSchedule::Run { t_start: t0, dt_sub: dt, n: 1, is_coarse: false }
    }

    /// Evaluates whether this domain can be extracted into a parallel Wave A or Wave B worker on this step.
    fn check_parallel_extract(&self, _bus: &CouplingBus<'_>, _sim: &Sim, _sched: &MultiRateSchedule, _dt: f64) -> bool {
        false
    }

    // --- Wave A / Control / Pre-Wave-B / Wave B Parallel & Sequential Execution ---
    /// Pre-step hook (`ControlPreStep`, `PreWaveBRom`, `PreWaveBThermalPrep`).
    fn pre_stage(&mut self, _stage: StageId, _cx: &mut StepContext<'_, '_>) -> Result<(), String> {
        Ok(())
    }

    /// Main-thread gather into `self` immediately prior to Wave A or Wave B pool extraction.
    fn prepare_gather(&mut self, _cx: &mut StepContext<'_, '_>) -> Result<(), String> {
        Ok(())
    }

    /// Thread-safe isolated solver executed either on a Rayon Wave worker or sequentially on main thread.
    fn step_isolated(&mut self, _iso: &IsolatedStepContext) -> Result<IsolatedStepOutcome, String> {
        Err(format!("domain {} does not implement step_isolated", self.name()))
    }

    /// Deterministic main-thread scatter immediately following Wave A or Wave B join barrier.
    fn scatter_post(&mut self, _cx: &mut StepContext<'_, '_>, _out: IsolatedStepOutcome) -> Result<(), String> {
        Ok(())
    }

    /// Coupled sequential step on the main thread (with full `&mut Sim` + `&mut CouplingBus`).
    fn step_coupled(&mut self, _cx: &mut StepContext<'_, '_>) -> Result<(), String> {
        Ok(())
    }

    /// Optional post-join barrier hook (e.g., `AsyncCfdFinish`, `Mag::pull_temp`, `Circuit` collect, `Rom::after`).
    fn post_join_barrier(&mut self, _stage: StageId, _cx: &mut StepContext<'_, '_>) -> Result<(), String> {
        Ok(())
    }

    // --- Chrono Mechanics Substep Coupling Hooks (Wave B) ---
    /// Executed once per macro step BEFORE Chrono substep loop (`Vbd`).
    fn on_mech_macro_pre(&mut self, _sim: &mut Sim, _macro_dt: f64) -> Result<(), String> {
        Ok(())
    }

    /// Returns `true` if `on_mech_substep_pre` advances Chrono itself (`HydroRt::step` via TDPF),
    /// replacing `sim.step(h)` and locking Chrono to fixed cadence.
    fn owns_sim_step(&self) -> bool {
        false
    }

    /// Executed before each Chrono substep `h` (`Cfd` when `sub_idx > 0`, `Tendon`, `Hydroelastic`,
    /// or `Hydro` when `owns_sim_step()` is `true`).
    fn on_mech_substep_pre(&mut self, _sim: &mut Sim, _sub_idx: usize, _h: f64) -> Result<(), String> {
        Ok(())
    }

    /// Executed once per macro step AFTER Chrono substep loop (`Sensors`, `Tendon`, `Hydroelastic`, `Vbd`).
    fn on_mech_macro_post(&mut self, _sim: &mut Sim) -> Result<(), String> {
        Ok(())
    }

    /// Executed once BEFORE strong-FSI `cfd_coupled_step` sub-iterations (`Tendon`, `Hydroelastic`, `Vbd`).
    fn on_cfd_coupled_pre(&mut self, _sim: &mut Sim, _macro_dt: f64) -> Result<(), String> {
        Ok(())
    }

    // --- Channels, Probes & Deferred Output ---
    fn output_slice(&self) -> &[f64] {
        &[]
    }
    fn flush_outputs(&mut self) {}
    fn has_step_probe_readers(&self) -> bool {
        false
    }

    // --- Reset & Checkpoint Persistence ---
    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
    fn capture_reset_state(&self) -> Option<Box<dyn DomainResetState>> {
        None
    }
    fn restore_reset_state(&mut self, _state: &dyn DomainResetState, _sim: &mut Sim) -> Result<(), String> {
        Err(format!("domain {} does not support state restore", self.name()))
    }
    fn reset_in_place(&mut self, _sim: &mut Sim) -> Result<(), String> {
        Ok(())
    }

    // --- Energy / Power-Bond Audit & Adaptive Guard ---
    /// Sadjina power-bond work residual term [J] accumulated in `DEFAULT_COSIM_SCHEDULE.power_bond_order`.
    fn power_bond_work(&self, _dt: f64, _latches: &StepBusLatches) -> f64 {
        0.0
    }
    /// Sadjina power-bond `(delta_E [J], scale_E [J])` pair for this domain (`Cfd`, `Thermal`).
    fn power_bond_terms(&self, _dt: f64) -> Option<(f64, f64)> {
        None
    }
    fn guard_margin(&self) -> Option<(f64, Option<f64>)> {
        None
    }

    // --- Visual Snapshots, Streaming Frames, Metrics, Curves, Audio & Live Inputs ---
    fn append_snapshot_fields(&mut self, _sim: &mut Sim, _mask: &SnapshotMask, _snap: &mut Snapshot) {}
    fn collect_run_summary(&mut self, _res: &mut CaseResult) {}
    fn apply_rt_fast_profile(&mut self, _steps: &PhysicsSteps) {}
    fn apply_live_control(&mut self, _target: &ControlTarget, _val: f64) -> Result<bool, String> {
        Ok(false)
    }
}

/// Fixed-slot O(1) owner of co-simulated [`DomainRuntime`] instances indexed by [`DomainId`].
pub struct DomainStore {
    slots: [Option<Box<dyn DomainRuntime>>; DomainId::COUNT],
}

impl Default for DomainStore {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DomainStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let active: Vec<DomainId> = self.iter().map(|(id, _)| id).collect();
        f.debug_struct("DomainStore").field("active", &active).finish()
    }
}

impl DomainStore {
    /// Creates an empty `DomainStore` with all [`DomainId::COUNT`] slots vacant.
    pub const fn new() -> Self {
        Self { slots: [const { None }; DomainId::COUNT] }
    }

    /// Inserts a concrete typed domain runtime into its canonical [`DomainTyped::DOMAIN_ID`] slot.
    #[inline]
    pub fn insert<T: DomainTyped>(&mut self, rt: T) {
        self.slots[T::DOMAIN_ID as usize] = Some(Box::new(rt));
    }

    /// Convenience helper: inserts `Some(rt)` into its canonical slot, doing nothing on `None`.
    #[inline]
    pub fn insert_opt<T: DomainTyped>(&mut self, rt: Option<T>) {
        if let Some(r) = rt {
            self.insert(r);
        }
    }

    /// Returns a previously taken boxed runtime into slot `id`.
    #[inline]
    pub fn put(&mut self, id: DomainId, rt: Box<dyn DomainRuntime>) {
        debug_assert_eq!(rt.id(), id, "mismatched DomainId on DomainStore::put");
        debug_assert!(self.slots[id as usize].is_none(), "double put into occupied DomainStore slot {id:?}");
        self.slots[id as usize] = Some(rt);
    }

    /// Returns a previously taken typed boxed runtime into its canonical [`DomainTyped::DOMAIN_ID`] slot.
    #[inline]
    pub fn put_typed<T: DomainTyped>(&mut self, rt: Box<T>) {
        self.put(T::DOMAIN_ID, rt);
    }

    /// Returns `true` if slot `id` is currently populated.
    #[inline]
    pub fn contains(&self, id: DomainId) -> bool {
        self.slots[id as usize].is_some()
    }

    /// Alias for [`DomainStore::contains`]: returns `true` if slot `id` is currently populated.
    #[inline]
    pub fn has(&self, id: DomainId) -> bool {
        self.contains(id)
    }

    /// Returns `true` if no domain slots are populated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    /// Number of currently populated domain slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Shared trait-object reference to slot `id`, if populated.
    #[inline]
    pub fn get(&self, id: DomainId) -> Option<&dyn DomainRuntime> {
        self.slots[id as usize].as_deref()
    }

    /// Mutable trait-object reference to slot `id`, if populated.
    #[inline]
    pub fn get_mut(&mut self, id: DomainId) -> Option<&mut (dyn DomainRuntime + 'static)> {
        self.slots[id as usize].as_deref_mut()
    }

    /// Removes and returns the boxed runtime in slot `id` for zero-lock parallel extraction.
    #[inline]
    pub fn take(&mut self, id: DomainId) -> Option<Box<dyn DomainRuntime>> {
        self.slots[id as usize].take()
    }

    /// Shared downcast reference to concrete runtime `T`.
    #[inline]
    pub fn get_typed<T: DomainTyped>(&self) -> Option<&T> {
        self.get(T::DOMAIN_ID)?.as_any().downcast_ref::<T>()
    }

    /// Mutable downcast reference to concrete runtime `T`.
    #[inline]
    pub fn get_mut_typed<T: DomainTyped>(&mut self) -> Option<&mut T> {
        self.get_mut(T::DOMAIN_ID)?.as_any_mut().downcast_mut::<T>()
    }

    /// Extracts and downcasts the boxed concrete runtime `T` from its canonical slot.
    #[inline]
    pub fn take_typed<T: DomainTyped>(&mut self) -> Option<Box<T>> {
        if !matches!(self.get(T::DOMAIN_ID), Some(r) if r.as_any().is::<T>()) {
            return None;
        }
        let b = self.take(T::DOMAIN_ID)?;
        b.into_any().downcast::<T>().ok()
    }

    /// Iterates over all populated slots in canonical [`DomainId::ALL`] order.
    pub fn iter(&self) -> impl Iterator<Item = (DomainId, &dyn DomainRuntime)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| slot.as_deref().map(|rt| (DomainId::ALL[i], rt)))
    }

    /// Mutably iterates over all populated slots in canonical [`DomainId::ALL`] order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (DomainId, &mut (dyn DomainRuntime + 'static))> {
        self.slots.iter_mut().enumerate().filter_map(|(i, slot)| slot.as_deref_mut().map(|rt| (DomainId::ALL[i], rt)))
    }

    // --- Schedule-driven helpers (always iterate explicit CosimSchedule slices) ---

    /// Returns `true` if any populated domain takes ownership of `Sim::step` (`HydroRt`).
    #[inline]
    pub fn has_sim_step_owner(&self) -> bool {
        self.iter().any(|(_, d)| d.owns_sim_step())
    }

    /// Returns `true` if any populated domain requires a strictly constant macro step
    /// (hydraulic MOC wave pipes or Chrono::FSI-TDPF wave hydrodynamics).
    #[inline]
    pub fn has_fixed_grid(&self) -> bool {
        self.iter().any(|(_, d)| d.has_fixed_grid())
    }

    /// Returns `true` if any populated domain samples result channels during stepping (`Control`).
    #[inline]
    pub fn has_step_probe_readers(&self) -> bool {
        self.iter().any(|(_, d)| d.has_step_probe_readers())
    }

    /// Flushes deferred output channel buffers across all populated domains in canonical order.
    pub fn flush_all_outputs(&mut self) {
        for (_, d) in self.iter_mut() {
            d.flush_outputs();
        }
    }

    /// Returns the flat output slice of slot `id`, or `&[]` if absent or non-slice-backed.
    #[inline]
    pub fn output_slice(&self, id: DomainId) -> &[f64] {
        self.get(id).map_or(&[], |d| d.output_slice())
    }

    /// Constructs a borrowed [`EvalCache`] over all 8 flat-slice domains in this store.
    #[inline]
    pub fn eval_cache(&self, conv: SolverConvSnap) -> EvalCache<'_> {
        self.eval_cache_with_overrides(conv, &[], &[])
    }

    /// Constructs a borrowed [`EvalCache`], substituting cached slow-worker `cfd_override` /
    /// `sph_override` slices when `Cfd` / `Sph` are temporarily offloaded to `omp-rt-slow`.
    #[inline]
    pub fn eval_cache_with_overrides<'a>(
        &'a self,
        conv: SolverConvSnap,
        cfd_override: &'a [f64],
        sph_override: &'a [f64],
    ) -> EvalCache<'a> {
        EvalCache {
            circuit: self.output_slice(DomainId::Circuit),
            thermal: self.output_slice(DomainId::Thermal),
            gas: self.output_slice(DomainId::Gas),
            cfd: self.get(DomainId::Cfd).map_or(cfd_override, |d| d.output_slice()),
            sph: self.get(DomainId::Sph).map_or(sph_override, |d| d.output_slice()),
            refrig: self.output_slice(DomainId::Refrig),
            hyd: self.output_slice(DomainId::Hyd),
            mag: self.output_slice(DomainId::Mag),
            conv,
            ..EvalCache::default()
        }
    }

    /// Captures owned `t = 0` reset snapshots for all [`ResetCapability::SnapshotClone`] domains.
    pub fn capture_reset_states(&self) -> [Option<Box<dyn DomainResetState>>; DomainId::COUNT] {
        let mut states = [const { None }; DomainId::COUNT];
        for (id, d) in self.iter() {
            if let Some(st) = d.capture_reset_state() {
                states[id as usize] = Some(st);
            }
        }
        states
    }

    /// Restores captured `t = 0` reset snapshots for all [`ResetCapability::SnapshotClone`] domains.
    pub fn restore_reset_states(
        &mut self,
        states: &[Option<Box<dyn DomainResetState>>; DomainId::COUNT],
        sim: &mut Sim,
    ) -> Result<(), String> {
        for &id in &DomainId::ALL {
            if let (Some(st), Some(d)) = (states[id as usize].as_deref(), self.get_mut(id)) {
                d.restore_reset_state(st, sim)?;
            }
        }
        Ok(())
    }

    /// Returns `true` if any populated domain applies active external forces to Chrono mechanics.
    #[inline]
    pub fn has_external_mech_load(&self) -> bool {
        self.iter().any(|(_, d)| d.applies_external_mech_load())
    }

    /// Reduces `max_stable_mech_dt()` across domains in explicit `order` (`f64::min`).
    pub fn min_stable_mech_dt(&self, order: &[DomainId]) -> Option<f64> {
        let mut best: Option<f64> = None;
        for &id in order {
            if let Some(dt_lim) = self.get(id).and_then(|d| d.max_stable_mech_dt()) {
                best = Some(best.map_or(dt_lim, |cur| cur.min(dt_lim)));
            }
        }
        best
    }

    /// Clamps adaptive coarse mechanics step `dt_coarse` by each domain's `max_stable_mech_dt()`
    /// floored at `dt_macro / 64.0`, strictly following `order`.
    pub fn clamp_adaptive_mech_dt(&self, order: &[DomainId], dt_macro: f64, mut dt_coarse: f64) -> f64 {
        let floor = dt_macro / 64.0;
        for &id in order {
            if let Some(dt_lim) = self.get(id).and_then(|d| d.max_stable_mech_dt()) {
                dt_coarse = dt_coarse.min(dt_lim.max(floor));
            }
        }
        dt_coarse
    }

    /// Runs `RomRt::before` (pre-Wave-B ROM input coupling) against `ThermalRt` and `Sim`.
    pub(crate) fn rom_before(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        if let Some(mut rom) = self.take_typed::<RomRt>() {
            let r = rom.before(sim, self.get_mut_typed::<ThermalRt>(), dt);
            self.put_typed(rom);
            r?;
        }
        Ok(())
    }

    /// Runs `RomRt::after` (post-Wave-B ROM output update) against `ThermalRt` and `Sim`.
    pub(crate) fn rom_after(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        if let Some(mut rom) = self.take_typed::<RomRt>() {
            let r = rom.after(sim, self.get_typed::<ThermalRt>(), dt);
            self.put_typed(rom);
            r?;
        }
        Ok(())
    }

    /// Runs `RomRt::prepare_static` before `Built::static_fields`.
    pub(crate) fn rom_prepare_static(&mut self, sim: &mut Sim) -> Result<(), String> {
        if let Some(mut rom) = self.take_typed::<RomRt>() {
            let r = rom.prepare_static(sim, self.get_mut_typed::<ThermalRt>());
            self.put_typed(rom);
            r?;
        }
        Ok(())
    }

    /// Runs `RomRt::finish_static` after `Built::static_fields`.
    pub(crate) fn rom_finish_static(&mut self, sim: &mut Sim) {
        if let Some(mut rom) = self.take_typed::<RomRt>() {
            rom.finish_static(sim, self.get_typed::<ThermalRt>());
            self.put_typed(rom);
        }
    }

    /// Runs `on_mech_macro_pre` for populated domains in explicit `order`.
    pub fn run_mech_macro_pre(&mut self, order: &[DomainId], sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        for &id in order {
            if let Some(d) = self.get_mut(id) {
                d.on_mech_macro_pre(sim, macro_dt)?;
            }
        }
        Ok(())
    }

    /// Runs `on_mech_substep_pre` for non-step-owning domains in explicit `order`.
    ///
    /// Used by adaptive mechanics stepping where the caller wraps `sim.step(h)` directly.
    pub fn run_mech_substep_pre(
        &mut self,
        order: &[DomainId],
        sim: &mut Sim,
        sub_idx: usize,
        h: f64,
    ) -> Result<(), String> {
        for &id in order {
            if let Some(d) = self.get_mut(id)
                && !d.owns_sim_step()
            {
                d.on_mech_substep_pre(sim, sub_idx, h)?;
            }
        }
        Ok(())
    }

    /// Runs `on_mech_substep_pre` in explicit `order`, delegating Chrono advancement to any
    /// `owns_sim_step()` domain (`HydroRt`) or falling back to `sim.step(h)`.
    pub fn run_mech_substep_and_step(
        &mut self,
        order: &[DomainId],
        sim: &mut Sim,
        sub_idx: usize,
        h: f64,
    ) -> Result<(), String> {
        let mut sim_stepped = false;
        for &id in order {
            if let Some(d) = self.get_mut(id) {
                let owns = d.owns_sim_step();
                d.on_mech_substep_pre(sim, sub_idx, h)?;
                if owns {
                    sim_stepped = true;
                }
            }
        }
        if !sim_stepped {
            sim.step(h)?;
        }
        Ok(())
    }

    /// Runs `on_mech_macro_post` for populated domains in explicit `order`.
    pub fn run_mech_macro_post(&mut self, order: &[DomainId], sim: &mut Sim) -> Result<(), String> {
        for &id in order {
            if let Some(d) = self.get_mut(id) {
                d.on_mech_macro_post(sim)?;
            }
        }
        Ok(())
    }

    /// Runs `on_cfd_coupled_pre` for populated domains in explicit `order` (`cfd_coupled_step`).
    pub fn run_cfd_coupled_pre(&mut self, order: &[DomainId], sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        for &id in order {
            if let Some(d) = self.get_mut(id) {
                d.on_cfd_coupled_pre(sim, macro_dt)?;
            }
        }
        Ok(())
    }

    /// Returns `true` when every populated domain in this store supports fast in-place `t = 0` reset.
    pub fn all_support_in_place_reset(&self) -> bool {
        self.iter().all(|(_, d)| d.reset_capability() != ResetCapability::Unsupported)
    }

    /// Resets populated `InPlaceMutate` domains in explicit `order`.
    pub fn reset_in_place_ordered(&mut self, order: &[DomainId], sim: &mut Sim) -> Result<(), String> {
        for &id in order {
            if let Some(d) = self.get_mut(id)
                && d.reset_capability() == ResetCapability::InPlaceMutate
            {
                d.reset_in_place(sim)?;
            }
        }
        Ok(())
    }

    /// Appends snapshot visualization fields in explicit `order`.
    pub fn append_snapshot_ordered(
        &mut self,
        order: &[DomainId],
        sim: &mut Sim,
        mask: &SnapshotMask,
        snap: &mut Snapshot,
    ) {
        for &id in order {
            if let Some(d) = self.get_mut(id) {
                d.append_snapshot_fields(sim, mask, snap);
            }
        }
    }
}

// =============================================================================
// Phase 1: Leaf Chrono Observer & Coupler `DomainRuntime` Implementations
// =============================================================================
//
// Implemented here for the 5 zero-peer Chrono leaf domains (`HydroelasticRt`,
// `TendonRt`, `SensorRt`, `VbdRt`, `HydroRt`) so domain crates stay decoupled
// from co-simulation scheduling details.

impl DomainTyped for HydroelasticRt {
    const DOMAIN_ID: DomainId = DomainId::Hydroelastic;
}

impl DomainRuntime for HydroelasticRt {
    fn id(&self) -> DomainId {
        DomainId::Hydroelastic
    }

    fn name(&self) -> &'static str {
        DomainId::Hydroelastic.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn max_stable_mech_dt(&self) -> Option<f64> {
        self.max_stable_dt()
    }

    fn applies_external_mech_load(&self) -> bool {
        true
    }

    fn on_mech_substep_pre(&mut self, sim: &mut Sim, _sub_idx: usize, h: f64) -> Result<(), String> {
        self.pre_step(sim, h)
    }

    fn on_mech_macro_post(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.post_step(sim)
    }

    fn on_cfd_coupled_pre(&mut self, sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        self.pre_step(sim, macro_dt)
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::InPlaceMutate
    }

    fn reset_in_place(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.reset_state();
        let _ = self.pre_step(sim, 0.0);
        Ok(())
    }

    fn append_snapshot_fields(&mut self, _sim: &mut Sim, mask: &SnapshotMask, snap: &mut Snapshot) {
        if mask.contacts {
            snap.contacts.extend(self.contact_dots());
        }
    }
}

impl DomainTyped for TendonRt {
    const DOMAIN_ID: DomainId = DomainId::Tendon;
}

impl DomainRuntime for TendonRt {
    fn id(&self) -> DomainId {
        DomainId::Tendon
    }

    fn name(&self) -> &'static str {
        DomainId::Tendon.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn max_stable_mech_dt(&self) -> Option<f64> {
        self.max_stable_dt()
    }

    fn applies_external_mech_load(&self) -> bool {
        true
    }

    fn on_mech_substep_pre(&mut self, sim: &mut Sim, _sub_idx: usize, h: f64) -> Result<(), String> {
        self.pre_step(sim, h)
    }

    fn on_mech_macro_post(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.post_step(sim)
    }

    fn on_cfd_coupled_pre(&mut self, sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        self.pre_step(sim, macro_dt)
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::InPlaceMutate
    }

    fn reset_in_place(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.reset_state();
        let _ = self.pre_step(sim, 0.0);
        Ok(())
    }

    fn append_snapshot_fields(&mut self, sim: &mut Sim, _mask: &SnapshotMask, snap: &mut Snapshot) {
        snap.mp.extend(self.mesh_snapshots(sim));
    }
}

impl DomainTyped for SensorRt {
    const DOMAIN_ID: DomainId = DomainId::Sensors;
}

impl DomainRuntime for SensorRt {
    fn id(&self) -> DomainId {
        DomainId::Sensors
    }

    fn name(&self) -> &'static str {
        DomainId::Sensors.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn on_mech_macro_post(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.update(sim)
    }

    fn reset_capability(&self) -> ResetCapability {
        if self.can_reset_in_place() { ResetCapability::InPlaceMutate } else { ResetCapability::Unsupported }
    }

    fn reset_in_place(&mut self, _sim: &mut Sim) -> Result<(), String> {
        self.reset_state();
        Ok(())
    }

    fn collect_run_summary(&mut self, res: &mut CaseResult) {
        res.sensor_raw = self.take_raw_captures();
    }
}

impl DomainTyped for VbdRt {
    const DOMAIN_ID: DomainId = DomainId::Vbd;
}

impl DomainRuntime for VbdRt {
    fn id(&self) -> DomainId {
        DomainId::Vbd
    }

    fn name(&self) -> &'static str {
        DomainId::Vbd.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn applies_external_mech_load(&self) -> bool {
        true
    }

    fn on_mech_macro_pre(&mut self, sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        self.pre_step(sim, macro_dt)
    }

    fn on_mech_macro_post(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.post_step(sim)
    }

    fn on_cfd_coupled_pre(&mut self, sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        self.pre_step(sim, macro_dt)
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }

    fn append_snapshot_fields(&mut self, _sim: &mut Sim, _mask: &SnapshotMask, snap: &mut Snapshot) {
        snap.mp.extend(self.mesh_snapshots());
    }
}

impl DomainTyped for HydroRt {
    const DOMAIN_ID: DomainId = DomainId::Hydro;
}

impl DomainRuntime for HydroRt {
    fn id(&self) -> DomainId {
        DomainId::Hydro
    }

    fn name(&self) -> &'static str {
        DomainId::Hydro.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn owns_sim_step(&self) -> bool {
        true
    }

    fn has_fixed_grid(&self) -> bool {
        true
    }

    fn on_mech_substep_pre(&mut self, sim: &mut Sim, _sub_idx: usize, h: f64) -> Result<(), String> {
        self.step(sim, h)
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for AeroRt {
    const DOMAIN_ID: DomainId = DomainId::Aero;
}

impl DomainRuntime for AeroRt {
    fn id(&self) -> DomainId {
        DomainId::Aero
    }

    fn name(&self) -> &'static str {
        DomainId::Aero.name()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }

    fn applies_external_mech_load(&self) -> bool {
        true
    }

    fn on_mech_substep_pre(&mut self, sim: &mut Sim, _sub_idx: usize, h: f64) -> Result<(), String> {
        self.pre_step(sim, h)
    }

    fn on_mech_macro_post(&mut self, sim: &mut Sim) -> Result<(), String> {
        self.post_step(sim)
    }

    fn on_cfd_coupled_pre(&mut self, sim: &mut Sim, macro_dt: f64) -> Result<(), String> {
        self.pre_step(sim, macro_dt)
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::InPlaceMutate
    }

    fn reset_in_place(&mut self, _sim: &mut Sim) -> Result<(), String> {
        self.reset_state();
        Ok(())
    }
}

// =============================================================================
// Phases 2-5: Remaining 12 Co-Simulated Domain `DomainRuntime` Implementations
// =============================================================================

macro_rules! impl_domain_identity {
    ($id:expr) => {
        fn id(&self) -> DomainId {
            $id
        }
        fn name(&self) -> &'static str {
            $id.name()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
        fn into_any(self: Box<Self>) -> Box<dyn Any> {
            self
        }
    };
}

struct ThermalResetState(ThermalRt);

impl DomainResetState for ThermalResetState {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl DomainTyped for CtlRt {
    const DOMAIN_ID: DomainId = DomainId::Control;
}

impl DomainRuntime for CtlRt {
    impl_domain_identity!(DomainId::Control);

    fn has_step_probe_readers(&self) -> bool {
        true
    }

    fn reset_capability(&self) -> ResetCapability {
        if self.can_reset_in_place() { ResetCapability::InPlaceMutate } else { ResetCapability::Unsupported }
    }

    fn reset_in_place(&mut self, _sim: &mut Sim) -> Result<(), String> {
        self.reset_state();
        Ok(())
    }
}

impl DomainTyped for CircuitRt {
    const DOMAIN_ID: DomainId = DomainId::Circuit;
}

impl DomainRuntime for CircuitRt {
    impl_domain_identity!(DomainId::Circuit);

    fn is_pure(&self) -> bool {
        self.pure
    }

    fn output_slice(&self) -> &[f64] {
        self.circuit.out.as_slice()
    }

    fn flush_outputs(&mut self) {
        CircuitRt::flush_outputs(self);
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for MagRuntime {
    const DOMAIN_ID: DomainId = DomainId::Mag;
}

impl DomainRuntime for MagRuntime {
    impl_domain_identity!(DomainId::Mag);

    fn is_pure(&self) -> bool {
        self.pure
    }

    fn output_slice(&self) -> &[f64] {
        self.out.as_slice()
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for VtRt {
    const DOMAIN_ID: DomainId = DomainId::Valvetrain;
}

impl DomainRuntime for VtRt {
    impl_domain_identity!(DomainId::Valvetrain);

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }

    fn append_snapshot_fields(&mut self, _sim: &mut Sim, _mask: &SnapshotMask, snap: &mut Snapshot) {
        snap.scalars = self.viz_values();
    }
}

impl DomainTyped for GasRt {
    const DOMAIN_ID: DomainId = DomainId::Gas;
}

impl DomainRuntime for GasRt {
    impl_domain_identity!(DomainId::Gas);

    fn is_pure(&self) -> bool {
        self.pure
    }

    fn output_slice(&self) -> &[f64] {
        self.net.out.as_slice()
    }

    fn flush_outputs(&mut self) {
        GasRt::flush_outputs(self);
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for CfdRt {
    const DOMAIN_ID: DomainId = DomainId::Cfd;
}

impl DomainRuntime for CfdRt {
    impl_domain_identity!(DomainId::Cfd);

    fn applies_external_mech_load(&self) -> bool {
        true
    }

    fn on_mech_substep_pre(&mut self, sim: &mut Sim, sub_idx: usize, h: f64) -> Result<(), String> {
        if sub_idx > 0 {
            self.refresh_cloud_drag(sim, h);
        }
        Ok(())
    }

    fn output_slice(&self) -> &[f64] {
        self.out.as_slice()
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }

    fn power_bond_terms(&self, dt: f64) -> Option<(f64, f64)> {
        let (es_c, de_c) = CfdRt::power_bond_work(self, dt);
        Some((de_c, es_c))
    }

    fn apply_rt_fast_profile(&mut self, _steps: &PhysicsSteps) {
        self.set_rt_fast_mode(true);
    }
}

impl DomainTyped for SphRt {
    const DOMAIN_ID: DomainId = DomainId::Sph;
}

impl DomainRuntime for SphRt {
    impl_domain_identity!(DomainId::Sph);

    fn output_slice(&self) -> &[f64] {
        self.out.as_slice()
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }

    fn apply_rt_fast_profile(&mut self, _steps: &PhysicsSteps) {
        self.mr_acc = 0.0;
    }
}

impl DomainTyped for MpmRt {
    const DOMAIN_ID: DomainId = DomainId::Mpm;
}

impl DomainRuntime for MpmRt {
    impl_domain_identity!(DomainId::Mpm);

    fn applies_external_mech_load(&self) -> bool {
        true
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }

    fn append_snapshot_fields(&mut self, _sim: &mut Sim, _mask: &SnapshotMask, snap: &mut Snapshot) {
        snap.particles.extend(self.particle_snapshots());
    }
}

impl DomainTyped for RefRt {
    const DOMAIN_ID: DomainId = DomainId::Refrig;
}

impl DomainRuntime for RefRt {
    impl_domain_identity!(DomainId::Refrig);

    fn is_pure(&self) -> bool {
        self.pure
    }

    fn output_slice(&self) -> &[f64] {
        self.out.as_slice()
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for HydRt {
    const DOMAIN_ID: DomainId = DomainId::Hyd;
}

impl DomainRuntime for HydRt {
    impl_domain_identity!(DomainId::Hyd);

    fn is_pure(&self) -> bool {
        self.pure
    }

    fn has_fixed_grid(&self) -> bool {
        !self.net.moc.is_empty()
    }

    fn output_slice(&self) -> &[f64] {
        self.out.as_slice()
    }

    fn flush_outputs(&mut self) {
        HydRt::flush_outputs(self);
    }

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for RomRt {
    const DOMAIN_ID: DomainId = DomainId::Rom;
}

impl DomainRuntime for RomRt {
    impl_domain_identity!(DomainId::Rom);

    fn reset_capability(&self) -> ResetCapability {
        ResetCapability::Unsupported
    }
}

impl DomainTyped for ThermalRt {
    const DOMAIN_ID: DomainId = DomainId::Thermal;
}

impl DomainRuntime for ThermalRt {
    impl_domain_identity!(DomainId::Thermal);

    fn is_pure(&self) -> bool {
        self.pure
    }

    fn output_slice(&self) -> &[f64] {
        self.out.as_slice()
    }

    fn flush_outputs(&mut self) {
        ThermalRt::flush_outputs(self);
    }

    fn reset_capability(&self) -> ResetCapability {
        if self.surfs.is_empty() && self.pumps.is_empty() {
            ResetCapability::SnapshotClone
        } else {
            ResetCapability::Unsupported
        }
    }

    fn capture_reset_state(&self) -> Option<Box<dyn DomainResetState>> {
        (self.reset_capability() == ResetCapability::SnapshotClone)
            .then(|| Box::new(ThermalResetState(self.clone())) as Box<dyn DomainResetState>)
    }

    fn restore_reset_state(&mut self, state: &dyn DomainResetState, _sim: &mut Sim) -> Result<(), String> {
        let snap = state
            .as_any()
            .downcast_ref::<ThermalResetState>()
            .ok_or_else(|| "invalid reset state for thermal domain".to_string())?;
        *self = snap.0.clone();
        Ok(())
    }

    fn power_bond_terms(&self, _dt: f64) -> Option<(f64, f64)> {
        Some(self.coupling_power_bond())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_send<T: Send>() {}

    #[derive(Debug)]
    struct DummyDomain {
        id: DomainId,
        val: f64,
        stable_dt: Option<f64>,
        reset: ResetCapability,
        reset_count: usize,
    }

    impl DomainRuntime for DummyDomain {
        fn id(&self) -> DomainId {
            self.id
        }

        fn name(&self) -> &'static str {
            self.id.name()
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn into_any(self: Box<Self>) -> Box<dyn Any> {
            self
        }

        fn max_stable_mech_dt(&self) -> Option<f64> {
            self.stable_dt
        }

        fn reset_capability(&self) -> ResetCapability {
            self.reset
        }

        fn reset_in_place(&mut self, _sim: &mut Sim) -> Result<(), String> {
            self.reset_count += 1;
            Ok(())
        }
    }

    impl DomainTyped for DummyDomain {
        const DOMAIN_ID: DomainId = DomainId::Tendon;
    }

    #[test]
    fn domain_id_count_and_dense_discriminants() {
        assert_eq!(DomainId::COUNT, 18);
        assert_eq!(DomainId::ALL.len(), DomainId::COUNT);
        let mut seen = HashSet::new();
        for (idx, &id) in DomainId::ALL.iter().enumerate() {
            assert_eq!(id as usize, idx, "DomainId::ALL[{idx}] discriminant mismatch");
            assert!(seen.insert(id), "duplicate DomainId {id:?}");
            assert!(!id.name().is_empty());
        }
    }

    #[test]
    fn domain_store_and_all_runtimes_are_send() {
        assert_send::<DomainStore>();
        assert_send::<Box<dyn DomainRuntime>>();
        assert_send::<Box<dyn DomainResetState>>();
        assert_send::<CtlRt>();
        assert_send::<CircuitRt>();
        assert_send::<MagRuntime>();
        assert_send::<VtRt>();
        assert_send::<GasRt>();
        assert_send::<CfdRt>();
        assert_send::<SphRt>();
        assert_send::<MpmRt>();
        assert_send::<RefRt>();
        assert_send::<HydRt>();
        assert_send::<RomRt>();
        assert_send::<ThermalRt>();
        assert_send::<HydroelasticRt>();
        assert_send::<TendonRt>();
        assert_send::<SensorRt>();
        assert_send::<VbdRt>();
        assert_send::<HydroRt>();
        assert_send::<AeroRt>();
    }

    #[test]
    fn domain_store_typed_insert_get_take_put_round_trip() {
        let mut store = DomainStore::new();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert!(!store.contains(DomainId::Tendon));
        assert!(store.all_support_in_place_reset());

        store.insert(DummyDomain {
            id: DomainId::Tendon,
            val: 42.0,
            stable_dt: Some(1e-3),
            reset: ResetCapability::InPlaceMutate,
            reset_count: 0,
        });
        assert!(!store.is_empty());
        assert_eq!(store.len(), 1);
        assert!(store.contains(DomainId::Tendon));
        assert!(store.all_support_in_place_reset());
        assert_eq!(store.get_typed::<DummyDomain>().unwrap().val, 42.0);

        store.get_mut_typed::<DummyDomain>().unwrap().val = 99.5;
        assert_eq!(store.get_typed::<DummyDomain>().unwrap().val, 99.5);

        let mut boxed = store.take_typed::<DummyDomain>().expect("take_typed should succeed");
        assert!(!store.contains(DomainId::Tendon));
        assert_eq!(store.len(), 0);
        assert_eq!(boxed.val, 99.5);
        boxed.val = 123.25;

        store.put_typed(boxed);
        assert!(store.has(DomainId::Tendon));
        assert!(store.contains(DomainId::Tendon));
        assert_eq!(store.get_typed::<DummyDomain>().unwrap().val, 123.25);

        // Verify iter / iter_mut visit populated slot with matching DomainId
        let ids: Vec<DomainId> = store.iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![DomainId::Tendon]);
        for (id, rt) in store.iter_mut() {
            assert_eq!(id, DomainId::Tendon);
            assert_eq!(rt.name(), "tendon");
        }

        // Verify Unsupported blocks all_support_in_place_reset
        store.put(
            DomainId::Hydro,
            Box::new(DummyDomain {
                id: DomainId::Hydro,
                val: 0.0,
                stable_dt: None,
                reset: ResetCapability::Unsupported,
                reset_count: 0,
            }),
        );
        assert!(!store.all_support_in_place_reset());
        assert_eq!(store.min_stable_mech_dt(DEFAULT_COSIM_SCHEDULE.chrono_substep_pre_order), Some(1e-3));
    }

    #[test]
    fn default_cosim_schedule_stage_invariants() {
        let s = &DEFAULT_COSIM_SCHEDULE;

        // Exact Wave A gather / scatter symmetry & sequence
        assert_eq!(s.wave_a_gather_order, &[DomainId::Sph, DomainId::Gas, DomainId::Circuit]);
        assert_eq!(s.wave_a_scatter_order, &[DomainId::Circuit, DomainId::Gas, DomainId::Sph]);
        assert_eq!(
            s.wave_a_seq_order,
            &[
                DomainId::Circuit,
                DomainId::Mag,
                DomainId::Gas,
                DomainId::Cfd,
                DomainId::Sph,
                DomainId::Mpm,
                DomainId::Refrig,
                DomainId::Hyd,
            ]
        );

        // Exact Chrono Wave B macro/substep ordering
        assert_eq!(s.chrono_macro_pre_order, &[DomainId::Vbd]);
        assert_eq!(
            s.chrono_substep_pre_order,
            &[DomainId::Cfd, DomainId::Tendon, DomainId::Hydroelastic, DomainId::Aero, DomainId::Hydro,]
        );
        assert_eq!(
            s.chrono_macro_post_order,
            &[DomainId::Sensors, DomainId::Tendon, DomainId::Hydroelastic, DomainId::Vbd, DomainId::Aero,]
        );
        assert_eq!(
            s.cfd_coupled_pre_order,
            &[DomainId::Tendon, DomainId::Hydroelastic, DomainId::Vbd, DomainId::Aero]
        );
        assert_eq!(
            s.cfd_coupled_post_order,
            &[DomainId::Tendon, DomainId::Hydroelastic, DomainId::Vbd, DomainId::Aero]
        );

        // Wave B join barrier strictly ascending seq_order
        assert!(!s.wave_b_join_order.is_empty());
        for w in s.wave_b_join_order.windows(2) {
            assert_eq!(w[0].stage, StageId::WaveBJoinAndBarrier);
            assert_eq!(w[1].stage, StageId::WaveBJoinAndBarrier);
            assert!(w[0].seq_order < w[1].seq_order, "wave_b_join_order seq_order must be strictly increasing");
        }

        // Exact power-bond, snapshot, and reset orders
        assert_eq!(s.power_bond_order, &[DomainId::Cfd, DomainId::Thermal, DomainId::Circuit]);
        assert_eq!(s.snapshot_mp_order, &[DomainId::Vbd, DomainId::Tendon]);
        assert_eq!(s.snapshot_contacts_order, &[DomainId::Hydroelastic]);
        assert_eq!(s.snapshot_particle_order, &[DomainId::Mpm]);
        assert_eq!(s.snapshot_scalars_order, &[DomainId::Valvetrain]);
        assert_eq!(
            s.reset_in_place_order,
            &[DomainId::Sensors, DomainId::Tendon, DomainId::Hydroelastic, DomainId::Aero, DomainId::Control]
        );

        // Every DomainId except Valvetrain (interleaved inside Gas's substep loop) appears explicitly
        // in at least one schedule slice.
        let mut scheduled = HashSet::new();
        for slice in [
            s.control_pre_order,
            s.wave_a_gather_order,
            s.wave_a_seq_order,
            s.wave_a_scatter_order,
            s.pre_wave_b_order,
            s.chrono_macro_pre_order,
            s.chrono_substep_pre_order,
            s.chrono_macro_post_order,
            s.power_bond_order,
        ] {
            for &id in slice {
                scheduled.insert(id);
            }
        }
        for act in s.wave_b_join_order {
            scheduled.insert(act.domain);
        }
        for id in DomainId::ALL {
            if id != DomainId::Valvetrain {
                assert!(scheduled.contains(&id), "DomainId::{id:?} missing from DEFAULT_COSIM_SCHEDULE");
            }
        }
    }
}

//! Headless stepped simulation: `step(u) -> y` for reinforcement-learning loops (`pyomp`), co-simulation (the exported
//! FMUs of [`crate::fmu_export`]) and hardware-in-the-loop style drivers.
//!
//! A [`CoSim`] assembles a Transient study exactly like the interactive real-time mode ([`crate::realtime`]) does:
//! the same assembly (`assemble_interactive`), the same study settings, the same live controls (actuators, sources,
//! drive references, heat sources, PID set-points, ... of `realtime::ControlTarget`) and the same result channels.
//! Unlike the real-time worker it has no clock, no frames and no thread: the caller decides when the next study step
//! `dt` is taken.
//!
//! * inputs: the live controls of the model, named `"<component> | <label>"` (for example `"Heater | Heat flow"`);
//!   a value set with [`CoSim::set_input`] is held (zero-order hold) until it is set again;
//! * outputs: the result channels of the model, named `"<component> | <channel>"` as in the Plots tab;
//! * one step advances every physics domain by the study step `dt` (`Built::step`), the controllers of the model are
//!   sampled at the start of the step like in a normal run.
//!
//! The assembly is done once per [`CoSim`]. [`CoSim::reset`] / [`CoSim::reset_in_place`] restores an in-memory `t = 0`
//! state snapshot in-place whenever all active domains support checkpoint restore (Chrono bodies, joints, shafts, FEA
//! and multiphysics solids via [`crate::chrono::Sim::state_save`] / [`crate::chrono::Sim::state_restore`], lumped
//! thermal networks via state clone, and multi-rate accumulators), falling back cleanly to full re-assembly when an
//! unsupported domain is present, contacts are active at reset time, or model parameters were mutated.

use crate::assemble::{self, Built, EvalCache, MultiRateState, Probe};
use crate::circuit::devices::SwitchKind;
use crate::circuit::engine::{self as eng, Circuit, Kind};
use crate::circuit::link::{
    InterfaceHistory, MotorLink, Runtime as CircuitRt, mech_of, push_electrodes, set_temps,
    static_self_heat, sync_machine, temps_of,
};
use crate::circuit::piezo;
use crate::model::{Project, StudyKind, Value};
use crate::realtime::{ControlTarget, LiveControl};

/// Diagnostics summarizing which parallel Wave A / Wave B overlaps executed in the co-simulation stepper.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveStats {
    /// Macro steps where Wave A overlapped pure-Rust pre-Chrono domain solves (`circuit` and/or `sph`
    /// concurrently with peer Wave-A domains) via `std::thread::scope`.
    pub wave_a_overlaps: u64,
    /// Macro steps where Wave B overlapped lumped `thermal` stepping concurrently with Chrono
    /// mechanics (`chrono_step_with`) via `std::thread::scope`.
    pub wave_b_overlaps: u64,
}

/// Multi-rate domain step schedule resolved for one outer macro step `[t0, t0 + dt]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MultiRateSchedule {
    /// Super-stepping domain (`phys_dt > dt`) has not yet accumulated a full domain step.
    Skip,
    /// Advance `n` equal steps of length `dt_sub` starting at `t_start` (`t_k = t_start + k * dt_sub`).
    ///
    /// * Equal rate (`phys_dt == 0` or `phys_dt ≈ dt`): `n = 1`, `t_start = t0`, `dt_sub = dt`, `is_coarse = false`.
    /// * Substepping (`0 < phys_dt < dt`): `n = ceil(dt / phys_dt).clamp(1, 10_000)`, `t_start = t0`,
    ///   `dt_sub = dt / n`, `is_coarse = false`.
    /// * Superstepping (`phys_dt > dt`) when due: `n = 1`, `t_start = t0 + dt - dt_acc`, `dt_sub = dt_acc`,
    ///   `is_coarse = true`.
    Run {
        t_start: f64,
        dt_sub: f64,
        n: usize,
        is_coarse: bool,
    },
}

impl MultiRateSchedule {
    /// Substep count `ceil(dt / phys_dt)` clamped to `[1, 10_000]`.
    #[inline]
    pub fn sub_count(dt: f64, phys_dt: f64) -> usize {
        (dt / phys_dt).ceil().clamp(1.0, 10_000.0) as usize
    }

    /// True when `phys_dt` is strictly finer than `dt` (substepping regime).
    #[inline]
    pub fn is_substep(dt: f64, phys_dt: f64) -> bool {
        phys_dt > 0.0 && phys_dt < dt * (1.0 - 1e-9)
    }

    /// True when `phys_dt` is strictly coarser than `dt` (superstepping regime).
    #[inline]
    pub fn is_superstep(dt: f64, phys_dt: f64) -> bool {
        phys_dt > dt * (1.0 + 1e-9)
    }

    /// Non-mutating check: true when a standard domain with accumulated time `acc` will run this macro step.
    #[inline]
    pub fn will_run(dt: f64, phys_dt: f64, acc: f64) -> bool {
        !Self::is_superstep(dt, phys_dt) || acc + dt >= phys_dt - 1e-12
    }

    /// Resolves a standard substep / superstep / equal schedule, advancing and flushing `acc` in-place.
    pub fn plan(t0: f64, dt: f64, phys_dt: f64, acc: &mut f64) -> Self {
        if Self::is_substep(dt, phys_dt) {
            let n = Self::sub_count(dt, phys_dt);
            Self::Run {
                t_start: t0,
                dt_sub: dt / n as f64,
                n,
                is_coarse: false,
            }
        } else if Self::is_superstep(dt, phys_dt) {
            *acc += dt;
            if *acc >= phys_dt - 1e-12 {
                let dt_d = *acc;
                *acc = 0.0;
                Self::Run {
                    t_start: t0 + dt - dt_d,
                    dt_sub: dt_d,
                    n: 1,
                    is_coarse: true,
                }
            } else {
                Self::Skip
            }
        } else {
            Self::Run {
                t_start: t0,
                dt_sub: dt,
                n: 1,
                is_coarse: false,
            }
        }
    }

    /// Like [`MultiRateSchedule::plan`], but when superstepping fires immediately on the first macro step
    /// (`!*started`), flushing `acc` (used by CFD).
    pub fn plan_start_immediate(t0: f64, dt: f64, phys_dt: f64, acc: &mut f64, started: &mut bool) -> Self {
        if Self::is_substep(dt, phys_dt) {
            let n = Self::sub_count(dt, phys_dt);
            Self::Run {
                t_start: t0,
                dt_sub: dt / n as f64,
                n,
                is_coarse: false,
            }
        } else if Self::is_superstep(dt, phys_dt) {
            *acc += dt;
            if !*started || *acc >= phys_dt - 1e-12 {
                let dt_d = *acc;
                *started = true;
                *acc = 0.0;
                Self::Run {
                    t_start: t0 + dt - dt_d,
                    dt_sub: dt_d,
                    n: 1,
                    is_coarse: true,
                }
            } else {
                Self::Skip
            }
        } else {
            Self::Run {
                t_start: t0,
                dt_sub: dt,
                n: 1,
                is_coarse: false,
            }
        }
    }

    /// Coarse-only cadence schedule (control): fires immediately on the first step, then whenever
    /// accumulated time reaches `phys_dt`; never substeps when `phys_dt <= dt`.
    pub fn plan_coarse_only(dt: f64, phys_dt: f64, acc: &mut f64, started: &mut bool) -> bool {
        if Self::is_superstep(dt, phys_dt) {
            if !*started {
                *started = true;
                *acc = 0.0;
                true
            } else {
                *acc += dt;
                if *acc >= phys_dt - 1e-12 {
                    *acc = 0.0;
                    true
                } else {
                    false
                }
            }
        } else {
            true
        }
    }

    /// Runs `f(k, n, t_sub, dt_sub, is_coarse)` for every scheduled step (0 invocations on `Skip`).
    /// Returns `Ok(true)` if at least one step ran, `Ok(false)` on `Skip`.
    pub fn for_each<E>(
        &self,
        mut f: impl FnMut(usize, usize, f64, f64, bool) -> Result<(), E>,
    ) -> Result<bool, E> {
        match *self {
            Self::Skip => Ok(false),
            Self::Run {
                t_start,
                dt_sub,
                n,
                is_coarse,
            } => {
                for k in 0..n {
                    f(k, n, t_start + k as f64 * dt_sub, dt_sub, is_coarse)?;
                }
                Ok(true)
            }
        }
    }

    /// Total duration [s] advanced by this scheduled run (`0.0` on `Skip`).
    #[inline]
    pub fn total_dt(&self) -> f64 {
        match *self {
            Self::Skip => 0.0,
            Self::Run { dt_sub, n, .. } => dt_sub * n as f64,
        }
    }
}

/// An input of the stepped model (one live control).
#[derive(Clone, Debug)]
pub struct CoSimInput {
    /// `"<component> | <label>"`, unique in the model
    pub name: String,
    pub comp: String,
    pub label: String,
    pub unit: String,
    pub min: f64,
    pub max: f64,
    pub initial: f64,
}

/// An output of the stepped model (one result channel).
#[derive(Clone, Debug)]
pub struct CoSimOutput {
    /// `"<component> | <channel>"`, unique in the model
    pub name: String,
    pub comp: String,
    pub channel: String,
    pub unit: String,
}

/// Captured `t = 0` state of the pure-Rust domains that support fast in-place restore alongside
/// Chrono's in-memory binary checkpoint (`Sim::state_save` / `Sim::state_restore`).
struct InitialState {
    thermal: Option<crate::thermal_net::Runtime>,
    mr: MultiRateState,
}

/// A model stepped by the caller. See the module documentation.
pub struct CoSim {
    project: Project,
    case: usize,
    b: Built,
    dt: f64,
    inputs: Vec<CoSimInput>,
    outputs: Vec<CoSimOutput>,
    targets: Vec<(ControlTarget, bool)>,
    /// value requested for every input and the value last applied to the solver
    u: Vec<f64>,
    /// inputs the caller has set: the others keep the model's own function of time
    touched: Vec<bool>,
    applied: Vec<Option<f64>>,
    steps: u64,
    /// `Some` when the initial `t = 0` state was captured and can be restored in-place.
    initial_state: Option<InitialState>,
    /// Set when model parameters (`set_case_param`, `set_param`) were modified since assembly so the
    /// next reset performs a full rebuild and captures a fresh `t = 0` snapshot.
    params_dirty: bool,
    /// Cumulative Wave A / Wave B parallel overlap counters across steps.
    wave_stats: WaveStats,
}

// Compile-time guard: CoSim owns a Chrono Sim (Send) and pure-Rust domain runtimes, so callers
// (such as GIL-released Python wrappers and Rayon-parallel vectorized environments) can safely
// move or lock independent CoSim instances across threads.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CoSim>();
};

/// Makes the names of `items` unique by appending ` #2`, ` #3`, ... to repeated ones.
fn unique(names: Vec<String>) -> Vec<String> {
    let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    names
        .into_iter()
        .map(|n| {
            let c = seen.entry(n.clone()).or_insert(0);
            *c += 1;
            if *c == 1 { n } else { format!("{n} #{c}") }
        })
        .collect()
}

/// Borrowed views of pure-Rust domain output buffers for zero-clone selected channel sampling.
struct DomainOuts<'a> {
    circuit: &'a [f64],
    thermal: &'a [f64],
    gas: &'a [f64],
    cfd: &'a [f64],
    sph: &'a [f64],
    refrig: &'a [f64],
    hyd: &'a [f64],
    mag: &'a [f64],
}

fn eval_probe_direct(sim: &mut crate::chrono::Sim, cache: &mut EvalCache<'_>, dom: &DomainOuts<'_>, p: &Probe) -> f64 {
    match p {
        Probe::Circuit(i) => dom.circuit.get(*i).copied().unwrap_or(0.0),
        Probe::Thermal(i) => dom.thermal.get(*i).copied().unwrap_or(0.0),
        Probe::Gas(i) => dom.gas.get(*i).copied().unwrap_or(0.0),
        Probe::Cfd(i) => dom.cfd.get(*i).copied().unwrap_or(0.0),
        Probe::Sph(i) => dom.sph.get(*i).copied().unwrap_or(0.0),
        Probe::Refrig(i) => dom.refrig.get(*i).copied().unwrap_or(0.0),
        Probe::Hyd(i) => dom.hyd.get(*i).copied().unwrap_or(0.0),
        Probe::Mag(i) => dom.mag.get(*i).copied().unwrap_or(0.0),
        Probe::Scaled(q, k) => k * eval_probe_direct(sim, cache, dom, q),
        Probe::Sum(v) => v.iter().map(|q| eval_probe_direct(sim, cache, dom, q)).sum(),
        Probe::Norm(v) => v.iter().map(|q| eval_probe_direct(sim, cache, dom, q).powi(2)).sum::<f64>().sqrt(),
        Probe::Prod(a, b) => eval_probe_direct(sim, cache, dom, a) * eval_probe_direct(sim, cache, dom, b),
        other => assemble::eval_probe(sim, cache, other),
    }
}

/// The project as a run sees it: subassemblies flattened for `case`, dropdown case parameters resolved.
fn resolved_project(project: &Project, case: usize) -> Result<Project, String> {
    let flat = match crate::subassembly::flatten_for_run_case(project, case) {
        Ok(Some(f)) => f,
        Ok(None) => project.clone(),
        Err(e) => return Err(format!("subassembly error: {e}")),
    };
    Ok(flat.resolve_choice_params(case).into_owned())
}

impl CoSim {
    /// Assembles and initializes `case` of `project` (a Transient study) for stepping.
    pub fn open(project: &Project, case: usize) -> Result<CoSim, String> {
        Self::open_with_threads(project, case, None)
    }

    /// Like [`CoSim::open`], optionally capping Chrono's OpenMP thread count to `threads.max(1)`.
    ///
    /// Vectorized callers (e.g. Rayon-parallel `VecEnv`) pass a per-environment thread budget so parallel
    /// environments do not oversubscribe CPU cores with nested Rayon × OpenMP threads even when the
    /// project specifies `study.threads > 0`.
    pub fn open_with_threads(project: &Project, case: usize, threads: Option<usize>) -> Result<CoSim, String> {
        let mut proj = resolved_project(&project.rooted(), case)?;
        if proj.study.kind != StudyKind::Transient {
            return Err(format!("stepped simulation needs a Transient study (the study is '{}')", proj.study.kind.name()));
        }
        if let Some(t) = threads {
            let cap = t.max(1);
            proj.study.threads = if proj.study.threads == 0 { cap } else { proj.study.threads.min(cap) };
        }
        let (mut b, dt) = Self::build(&proj, case)?;
        let initial_state = Self::capture_initial_state(&mut b);
        let controls: Vec<&LiveControl> = b.live_controls.iter().collect();
        let in_names = unique(controls.iter().map(|c| format!("{} | {}", c.comp_name, c.label)).collect());
        let inputs: Vec<CoSimInput> = controls
            .iter()
            .zip(in_names)
            .map(|(c, name)| CoSimInput { name, comp: c.comp_name.clone(), label: c.label.clone(), unit: c.unit.clone(), min: c.min, max: c.max, initial: c.initial })
            .collect();
        let targets: Vec<(ControlTarget, bool)> = controls.iter().map(|c| (c.target.clone(), c.is_position)).collect();
        let out_names = unique(b.channels.iter().map(|c| format!("{} | {}", c.comp, c.name)).collect());
        let outputs: Vec<CoSimOutput> = b
            .channels
            .iter()
            .zip(out_names)
            .map(|(c, name)| CoSimOutput { name, comp: c.comp.clone(), channel: c.name.clone(), unit: c.unit.clone() })
            .collect();
        let u: Vec<f64> = inputs.iter().map(|i| i.initial).collect();
        let n = u.len();
        Ok(CoSim {
            project: proj,
            case,
            b,
            dt,
            inputs,
            outputs,
            targets,
            u,
            touched: vec![false; n],
            applied: vec![None; n],
            steps: 0,
            initial_state,
            params_dirty: false,
            wave_stats: WaveStats::default(),
        })
    }

    /// Returns `true` when every active domain on `b` can be restored cleanly in-place without full re-assembly.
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

    /// Captures the `t = 0` initial state of Chrono (`Sim::state_save`) and eligible Rust domains.
    /// Returns `None` if any domain lacks in-place restore or Chrono cannot checkpoint the system.
    fn capture_initial_state(b: &mut Built) -> Option<InitialState> {
        if !Self::domains_support_in_place(b) {
            return None;
        }
        b.sim.state_save().ok()?;
        Some(InitialState { thermal: b.thermal.clone(), mr: b.mr.clone() })
    }

    /// Assembly, study settings, initialization and the controller sample at t = 0 (as the real-time worker does).
    fn build(proj: &Project, case: usize) -> Result<(Built, f64), String> {
        let issues = crate::validate::validate(proj);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(proj)).collect();
        if !errors.is_empty() {
            return Err(format!("the model is not valid:\n  - {}", errors.join("\n  - ")));
        }
        let mut b = assemble::assemble_interactive(proj, case)?;
        if let Some(s) = b.sensors.as_mut() {
            // Keep only the latest raw camera frame / LiDAR scan per sensor so long RL rollouts do not grow RAM unboundedly.
            s.set_latest_only(true);
        }
        crate::control::label_units(&mut b, proj);
        crate::run::apply_study_settings(&mut b, proj, None, &mut |_| {});
        b.sim.initialize()?;
        let dt = proj.study.dt.max(crate::scope::min_dt_for(proj));
        crate::control::sample(&mut b, 0.0)?;
        Ok((b, dt))
    }

    /// `true` if the next [`CoSim::reset_in_place`] can restore the captured `t = 0` snapshot in-place
    /// (assuming no active contacts exist at reset time).
    pub fn can_reset_in_place(&self) -> bool {
        self.initial_state.is_some() && !self.params_dirty
    }

    /// Restores the simulation to `t = 0` in-place from the captured initial snapshot when possible,
    /// avoiding Chrono system teardown and re-assembly.
    ///
    /// Returns `Ok(true)` if the fast in-place restore was used, or `Ok(false)` if the call fell back
    /// to [`CoSim::reset_full`] (e.g. unsupported co-simulated domain, active contacts at reset time,
    /// Chrono checkpoint rejection, or parameters modified via [`CoSim::set_case_param`] / [`CoSim::set_param`]).
    pub fn reset_in_place(&mut self) -> Result<bool, String> {
        // Active contacts may hold tangential friction history in Chrono's contact container;
        // fall back to full rebuild when contacts are active at the reset instant.
        if !self.params_dirty && self.initial_state.is_some() && self.b.sim.activity_probe().n_contacts == 0 {
            // Disable live-control overrides BEFORE state_restore() so Chrono's internal Update()
            // evaluates original t = 0 functions rather than stale episode overrides.
            for (target, _) in &self.targets {
                crate::realtime::apply_live_control(&mut self.b, target, false, 0.0, 0.0);
            }
            if self.b.sim.state_restore().is_ok() {
                // Re-apply live gravity (in case set_gravity updated it since assembly).
                self.b.sim.set_gravity(self.project.study.gravity);
                if let Some(snap) = &self.initial_state {
                    self.b.thermal = snap.thermal.clone();
                    self.b.mr = snap.mr.clone();
                }
                if let Some(s) = self.b.sensors.as_mut() {
                    s.reset_state();
                }
                if let Some(td) = self.b.tendon.as_mut() {
                    td.reset_state();
                    let _ = td.pre_step(&mut self.b.sim, 0.0);
                }
                if let Some(he) = self.b.hydroelastic.as_mut() {
                    he.reset_state();
                    let _ = he.pre_step(&mut self.b.sim, 0.0);
                }
                if let Some(c) = self.b.control.as_mut() {
                    c.reset_state();
                }
                let _ = crate::control::sample(&mut self.b, 0.0);
                self.b.log.clear();
                self.u = self.inputs.iter().map(|i| i.initial).collect();
                self.touched.fill(false);
                self.applied.fill(None);
                self.steps = 0;
                self.wave_stats = WaveStats::default();
                return Ok(true);
            }
        }
        self.reset_full()?;
        Ok(false)
    }

    /// Destroys and re-assembles the model from `self.project`, resetting to `t = 0` and capturing a fresh
    /// initial state snapshot for subsequent [`CoSim::reset_in_place`] calls.
    pub fn reset_full(&mut self) -> Result<(), String> {
        let (mut b, dt) = Self::build(&self.project, self.case)?;
        let initial_state = Self::capture_initial_state(&mut b);
        if b.live_controls.len() == self.targets.len() {
            self.targets = b.live_controls.iter().map(|c| (c.target.clone(), c.is_position)).collect();
            for (inp, ctrl) in self.inputs.iter_mut().zip(b.live_controls.iter()) {
                inp.min = ctrl.min;
                inp.max = ctrl.max;
                inp.initial = ctrl.initial;
            }
        }
        self.b = b;
        self.dt = dt;
        self.initial_state = initial_state;
        self.params_dirty = false;
        self.u = self.inputs.iter().map(|i| i.initial).collect();
        self.touched = vec![false; self.u.len()];
        self.applied = vec![None; self.u.len()];
        self.steps = 0;
        self.wave_stats = WaveStats::default();
        Ok(())
    }

    /// Resets the model to time 0 and its initial state, using fast in-place restore when supported
    /// and falling back cleanly to full re-assembly otherwise.
    pub fn reset(&mut self) -> Result<(), String> {
        self.reset_in_place()?;
        Ok(())
    }

    /// Updates gravity `[gx, gy, gz]` [m/s²] in-place without rebuilding or invalidating the `t = 0` snapshot.
    pub fn set_gravity(&mut self, g: [f64; 3]) -> Result<(), String> {
        if !g.iter().all(|v| v.is_finite()) {
            return Err("gravity components must be finite".into());
        }
        self.project.study.gravity = g;
        self.b.sim.set_gravity(g);
        Ok(())
    }

    /// Updates a numeric case parameter for the active case; the next [`CoSim::reset`] / [`CoSim::reset_in_place`]
    /// rebuilds with the updated value and refreshes the `t = 0` snapshot.
    pub fn set_case_param(&mut self, name: &str, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err(format!("case parameter '{name}': value is not finite"));
        }
        let key = name.trim();
        let idx = self
            .project
            .cases
            .params
            .iter()
            .position(|p| p.name == key)
            .or_else(|| self.project.cases.params.iter().position(|p| p.name.eq_ignore_ascii_case(key)))
            .ok_or_else(|| format!("no numeric case parameter '{name}'"))?;
        let param = &mut self.project.cases.params[idx];
        if param.values.len() <= self.case {
            let fill = param.values.last().copied().unwrap_or(value);
            param.values.resize(self.case + 1, fill);
        }
        param.values[self.case] = value;
        self.params_dirty = true;
        Ok(())
    }

    /// Updates a numeric attribute on a component by name; the next [`CoSim::reset`] / [`CoSim::reset_in_place`]
    /// rebuilds with the updated value and refreshes the `t = 0` snapshot.
    pub fn set_param(&mut self, component: &str, key: &str, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err(format!("{component}.{key}: value is not finite"));
        }
        let cname = component.trim();
        let idx = self
            .project
            .components
            .iter()
            .position(|c| c.name == cname)
            .or_else(|| self.project.components.iter().position(|c| c.name.eq_ignore_ascii_case(cname)))
            .ok_or_else(|| format!("no component '{component}'"))?;
        let comp = &mut self.project.components[idx];
        comp.params.insert(key.trim().to_string(), Value::Num(value));
        self.params_dirty = true;
        Ok(())
    }

    /// The study step [s] taken by [`CoSim::step`].
    pub fn dt(&self) -> f64 {
        self.dt
    }
    /// End time of the study [s] (a stepped simulation may run beyond it).
    pub fn t_end(&self) -> f64 {
        self.project.study.t_end
    }
    /// Simulation time [s].
    pub fn time(&mut self) -> f64 {
        self.b.sim.time()
    }
    /// Steps taken since the assembly.
    pub fn steps(&self) -> u64 {
        self.steps
    }
    pub fn inputs(&self) -> &[CoSimInput] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[CoSimOutput] {
        &self.outputs
    }
    /// The assembled (and flattened) project the stepper runs.
    pub fn project(&self) -> &Project {
        &self.project
    }
    pub fn input_index(&self, name: &str) -> Option<usize> {
        let t = name.trim();
        self.inputs.iter().position(|i| i.name == t).or_else(|| self.inputs.iter().position(|i| i.name.eq_ignore_ascii_case(t)))
    }
    pub fn output_index(&self, name: &str) -> Option<usize> {
        let t = name.trim();
        self.outputs.iter().position(|o| o.name == t).or_else(|| self.outputs.iter().position(|o| o.name.eq_ignore_ascii_case(t)))
    }

    /// Sets input `i`; the value is held until it is set again. Values are clamped to the range of the control. An input
    /// that is never set keeps the function of time the model gives it.
    pub fn set_input(&mut self, i: usize, value: f64) -> Result<(), String> {
        let spec = self.inputs.get(i).ok_or_else(|| format!("no input {i} (the model has {})", self.inputs.len()))?;
        if !value.is_finite() {
            return Err(format!("input '{}': the value is not finite", spec.name));
        }
        self.u[i] = value.clamp(spec.min, spec.max);
        self.touched[i] = true;
        Ok(())
    }

    /// Sets all inputs (`values` in the order of [`CoSim::inputs`]).
    pub fn set_inputs(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != self.inputs.len() {
            return Err(format!("{} input value(s) given, the model has {} input(s)", values.len(), self.inputs.len()));
        }
        for (i, v) in values.iter().enumerate() {
            self.set_input(i, *v)?;
        }
        Ok(())
    }

    /// Current value of input `i` (the held value).
    pub fn input_value(&self, i: usize) -> Option<f64> {
        self.u.get(i).copied()
    }

    /// Imposes the held inputs on the solvers (changed values only). Position-type controls (Chrono functions) also
    /// get the velocity the step implies, so a moving target is followed smoothly.
    fn apply_inputs(&mut self) {
        let dt = self.dt;
        for i in 0..self.u.len() {
            if !self.touched[i] {
                continue;
            }
            let (target, is_position) = (&self.targets[i].0, self.targets[i].1);
            let v = self.u[i];
            let prev = self.applied[i];
            if prev == Some(v) && !is_position {
                continue;
            }
            // a position control is applied at every step: its velocity is zero again once the target is reached
            let deriv = if is_position { prev.map(|p| (v - p) / dt).unwrap_or(0.0) } else { 0.0 };
            crate::realtime::apply_live_control(&mut self.b, target, true, v, deriv);
            self.applied[i] = Some(v);
        }
    }

    /// Advances the model by one study step `dt` with the held inputs.
    pub fn step(&mut self) -> Result<(), String> {
        self.apply_inputs();
        self.b.step_with_stats(self.dt, &mut self.wave_stats)?;
        self.steps += 1;
        Ok(())
    }

    /// Parallel Wave A / Wave B overlap diagnostics recorded since assembly or reset.
    pub fn wave_stats(&self) -> WaveStats {
        self.wave_stats
    }

    /// Advances the model by `n` (at least 1) study steps `dt` with the held inputs.
    pub fn step_n(&mut self, n: usize) -> Result<(), String> {
        let count = n.max(1);
        for _ in 0..count {
            self.step()?;
        }
        Ok(())
    }

    /// Advances by `h` seconds, which must be a multiple of the study step; returns the number of steps.
    pub fn advance(&mut self, h: f64) -> Result<usize, String> {
        if !(h.is_finite() && h > 0.0) {
            return Err(format!("the step {h} s must be positive"));
        }
        let n = (h / self.dt).round().max(1.0);
        if (n * self.dt - h).abs() > 1e-6 * h.max(self.dt) {
            return Err(format!("the step {h} s is not a multiple of the model's study step {} s", self.dt));
        }
        for _ in 0..n as usize {
            self.step()?;
        }
        Ok(n as usize)
    }

    /// All result channels at the current time, in the order of [`CoSim::outputs`].
    pub fn sample(&mut self) -> Vec<f64> {
        crate::run::record_sample(&mut self.b)
    }

    /// Evaluates only the result channels listed in `out_indices` into `dst` without cloning pure-Rust
    /// domain output vectors or evaluating unselected channels.
    pub fn sample_selected_into(&mut self, out_indices: &[usize], dst: &mut [f64]) -> Result<(), String> {
        if dst.len() != out_indices.len() {
            return Err(format!("output buffer length {} does not match {} requested channel(s)", dst.len(), out_indices.len()));
        }
        let n_ch = self.b.channels.len();
        for &k in out_indices {
            if k >= n_ch {
                return Err(format!("output index {k} out of range (model has {n_ch})"));
            }
        }
        {
            let Built { sim, channels, circuit, thermal, gas, cfd, sph, refrig, hyd, mag, .. } = &mut self.b;
            let dom = DomainOuts {
                circuit: circuit.as_ref().map_or(&[], |c| c.circuit.out.as_slice()),
                thermal: thermal.as_ref().map_or(&[], |t| t.out.as_slice()),
                gas: gas.as_ref().map_or(&[], |g| g.net.out.as_slice()),
                cfd: cfd.as_ref().map_or(&[], |c| c.out.as_slice()),
                sph: sph.as_ref().map_or(&[], |s| s.out.as_slice()),
                refrig: refrig.as_ref().map_or(&[], |r| r.out.as_slice()),
                hyd: hyd.as_ref().map_or(&[], |h| h.out.as_slice()),
                mag: mag.as_ref().map_or(&[], |m| m.out.as_slice()),
            };
            let mut cache = EvalCache::default();
            for (slot, &k) in dst.iter_mut().zip(out_indices.iter()) {
                *slot = eval_probe_direct(sim, &mut cache, &dom, &channels[k].probe);
            }
        }
        if let Some(c) = self.b.circuit.as_mut() {
            c.circuit.reset_holds();
        }
        Ok(())
    }

    /// `step(u) -> y`: sets all inputs, takes one study step and returns all outputs.
    pub fn step_with(&mut self, u: &[f64]) -> Result<Vec<f64>, String> {
        self.set_inputs(u)?;
        self.step()?;
        Ok(self.sample())
    }

    /// Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`),
    /// returned as `(component_name, kind)` pairs in model order.
    pub fn sensor_names(&self) -> Vec<(String, String)> {
        let Some(rt) = self.b.sensors.as_ref() else {
            return Vec::new();
        };
        rt.raw_captures().iter().map(|r| (r.comp.clone(), r.kind.clone())).collect()
    }

    fn find_raw_capture(&self, comp: &str) -> Option<&crate::sensors::SensorRawCapture> {
        let rt = self.b.sensors.as_ref()?;
        let t = comp.trim();
        rt.raw_captures()
            .iter()
            .find(|r| r.comp == t)
            .or_else(|| rt.raw_captures().iter().find(|r| r.comp.eq_ignore_ascii_case(t)))
    }

    /// Borrowed view of the latest captured RGBA8 frame for color camera `comp` (`store_raw = true`):
    /// `(width, height, time_s, rgba_slice)` without cloning the pixel buffer.
    pub fn camera_rgba_ref(&self, comp: &str) -> Option<(u32, u32, f64, &[u8])> {
        let frame = self.find_raw_capture(comp)?.latest_rgba()?;
        Some((frame.width, frame.height, frame.t, &frame.rgba))
    }

    /// Borrowed view of the latest captured depth frame for depth camera `comp` (`store_raw = true`):
    /// `(width, height, time_s, depth_m_slice)` without cloning the pixel buffer.
    pub fn camera_depth_ref(&self, comp: &str) -> Option<(u32, u32, f64, &[f32])> {
        let frame = self.find_raw_capture(comp)?.latest_depth()?;
        Some((frame.width, frame.height, frame.t, &frame.depth))
    }

    /// Borrowed view of the latest captured LiDAR XYZI point cloud for `comp` (`store_raw = true`):
    /// `(time_s, points_xyzi_slice)` without cloning the point buffer.
    pub fn lidar_points_ref(&self, comp: &str) -> Option<(f64, &[[f32; 4]])> {
        let cloud = self.find_raw_capture(comp)?.latest_lidar()?;
        Some((cloud.t, &cloud.points))
    }

    /// Latest captured RGBA8 frame for color camera `comp` (`store_raw = true`):
    /// `(width, height, time_s, rgba_bytes)` where `rgba_bytes.len() == 4 * width * height`.
    /// Returns `None` if no matching raw-capturing color camera exists or no frame has arrived yet.
    pub fn camera_rgba(&self, comp: &str) -> Option<(u32, u32, f64, Vec<u8>)> {
        let (w, h, t, buf) = self.camera_rgba_ref(comp)?;
        Some((w, h, t, buf.to_vec()))
    }

    /// Latest captured depth frame for depth camera `comp` (`store_raw = true`):
    /// `(width, height, time_s, depth_m)` where `depth_m.len() == width * height` in meters [m].
    /// Returns `None` if no matching raw-capturing depth camera exists or no frame has arrived yet.
    pub fn camera_depth(&self, comp: &str) -> Option<(u32, u32, f64, Vec<f32>)> {
        let (w, h, t, buf) = self.camera_depth_ref(comp)?;
        Some((w, h, t, buf.to_vec()))
    }

    /// Latest captured LiDAR XYZI point cloud for `comp` (`store_raw = true`):
    /// `(time_s, points_xyzi)` where each point is `[x, y, z, intensity]` (`x, y, z` [m] in sensor frame).
    /// Returns `None` if no matching raw-capturing LiDAR exists or no scan has arrived yet.
    pub fn lidar_points(&self, comp: &str) -> Option<(f64, Vec<[f32; 4]>)> {
        let (t, pts) = self.lidar_points_ref(comp)?;
        Some((t, pts.to_vec()))
    }

    /// Log lines the model produced while running (warnings of the solvers).
    pub fn take_log(&mut self) -> Vec<String> {
        std::mem::take(&mut self.b.log)
    }
}

// =================================================================================================
// Master Multi-Domain Co-Simulation Stepper (`Built::step`, `do_static`, `chrono_step_with`)
// =================================================================================================

/// Discrete geometric step ladder [s] for adaptive Chrono mechanics stepping.
/// Quantizing adaptive steps onto fixed rungs lets Chrono's modified-Newton
/// `JacobianUpdate::AUTOMATIC` reuse sparse LU factorizations across consecutive steps
/// without triggering the 2% step-size change refresh guard.
const MECH_STEP_LADDER: [f64; 6] = [5e-4, 1e-3, 2e-3, 5e-3, 10e-3, 20e-3];

/// Largest rung in `{dt_fine} U (MECH_STEP_LADDER ∩ (dt_fine, dt_coarse)) U {dt_coarse}`
/// not exceeding `h`.
fn snap_ladder_floor(h: f64, dt_fine: f64, dt_coarse: f64) -> f64 {
    let dt_fine = dt_fine.min(dt_coarse);
    if !h.is_finite() || !dt_fine.is_finite() || !dt_coarse.is_finite() {
        return dt_fine;
    }
    let h_lim = h.clamp(dt_fine, dt_coarse) * (1.0 + 1e-9);
    let mut best = dt_fine;
    for &r in &MECH_STEP_LADDER {
        if r > dt_fine * (1.0 + 1e-9) && r < dt_coarse * (1.0 - 1e-9) && r <= h_lim {
            best = r;
        }
    }
    if dt_coarse <= h_lim {
        best = dt_coarse;
    }
    best
}

/// Promotes `cur` by `1.5x` (or one rung when `1.5 * cur` falls below the next discrete rung)
/// on the quantized step ladder, bounded above by `dt_coarse`.
fn next_ladder_up(cur: f64, dt_fine: f64, dt_coarse: f64) -> f64 {
    let dt_fine = dt_fine.min(dt_coarse);
    let target = (cur * 1.5).min(dt_coarse);
    let floored = snap_ladder_floor(target, dt_fine, dt_coarse);
    if floored > cur * (1.0 + 1e-9) {
        return floored;
    }
    for &r in &MECH_STEP_LADDER {
        if r > cur * (1.0 + 1e-9) && r > dt_fine * (1.0 + 1e-9) && r < dt_coarse * (1.0 - 1e-9) {
            return r;
        }
    }
    dt_coarse
}

/// State (angle counted from the start, speed, acceleration) of a motor link shaft relative to its housing.
fn link_state_sim(sim: &mut crate::chrono::Sim, l: &MotorLink) -> [f64; 3] {
    let mut s = sim.shaft_get(l.shaft);
    // a machine on a moving housing turns relative to its stator
    if let Some(h) = l.housing {
        let sh = sim.shaft_get(h);
        for k in 0..3 {
            s[k] -= sh[k];
        }
    }
    s[0] -= l.theta0;
    s
}

/// Gather phase for the electrical circuit: reads motor shaft kinematics from Chrono, synchronizes
/// machine elements at `t0`, and computes extrapolated speeds `(w_bar, w_start)`.
fn prepare_circuit_motors(
    sim: &mut crate::chrono::Sim,
    rt: &mut CircuitRt,
    dt: f64,
    adaptive_extrap: bool,
) -> (Vec<f64>, Vec<f64>) {
    let t0 = rt.circuit.t;
    if rt.motor_omega_hist.len() != rt.links.len() {
        rt.motor_omega_hist.resize(rt.links.len(), InterfaceHistory::new(1e-3));
    }
    let mut w_bar = Vec::with_capacity(rt.links.len());
    let mut w_start = Vec::with_capacity(rt.links.len());
    for (li, l) in rt.links.iter().enumerate() {
        let s = link_state_sim(sim, l);
        sync_machine(&mut rt.circuit.elems[l.elem].kind, s, t0);
        w_start.push(s[1]);
        let wb = if adaptive_extrap {
            let hist = &mut rt.motor_omega_hist[li];
            hist.push(s[1], dt);
            let zoh_drop = hist.event_zoh || hist.is_kink();
            let v = if zoh_drop { s[1] } else { s[1] + 0.5 * dt * s[2] };
            hist.clear_event();
            v
        } else {
            s[1] + 0.5 * dt * s[2]
        };
        w_bar.push(wb);
    }
    (w_bar, w_start)
}

/// Counts total switching operations across all `el_thermostat` elements.
fn thermostat_ops_total(circuit: &Circuit) -> u64 {
    circuit
        .elems
        .iter()
        .filter_map(|e| match &e.kind {
            Kind::R { heat: Some(h), .. } => h.hyst.map(|hy| hy.ops),
            _ => None,
        })
        .sum()
}

/// Scatter phase for the electrical circuit after `rt.circuit.advance(dt)` succeeds: emits solenoid
/// range warnings, advances piezo hysteresis, pushes electrode voltages and motor shaft torques to
/// Chrono, records Sadjina power-bond snapshots, and updates thermostat event counters.
#[allow(clippy::too_many_arguments)]
fn finish_circuit_scatter(
    sim: &mut crate::chrono::Sim,
    log: &mut Vec<String>,
    mr: &mut MultiRateState,
    rt: &mut CircuitRt,
    dt: f64,
    w_bar: Vec<f64>,
    w_start: Vec<f64>,
    track_power_bond: bool,
    motor_bonds: &mut Vec<(MotorLink, f64, f64, f64)>,
    step_event: &mut bool,
) {
    // a solenoid plunger that is well outside the stroke range of its 2D flux table (more than 5 % of the
    // stroke beyond an edge, so the small penetration of a soft stop at the edge is not reported): the table
    // is continued linearly with its edge slope and the force is held at its edge value, say so once
    for e in rt.circuit.elems.iter_mut() {
        if let Kind::Solenoid(s) = &mut e.kind
            && !s.x_out_warned
            && let Some((lo, hi)) = s.table_range()
            && (s.mech.theta < lo - 0.05 * (hi - lo) || s.mech.theta > hi + 0.05 * (hi - lo))
        {
            s.x_out_warned = true;
            log.push(format!(
                "{}: the plunger position {:.4e} m is outside the stroke range [{:.4e}, {:.4e}] m of the 2D flux table: beyond the table the flux linkage is continued linearly with its edge slope and the electromagnetic force is held at its edge value; extend the table or restrict the stops",
                e.comp, s.mech.theta, lo, hi
            ));
        }
    }
    piezo::hysteresis_step(&mut rt.piezo, &mut rt.circuit.elems);
    push_electrodes(sim, rt);
    for ((l, wb), w0) in rt.links.iter().zip(w_bar).zip(w_start) {
        if let Some(m) = mech_of(&mut rt.circuit.elems[l.elem].kind) {
            let t_avg = m.t_int / dt;
            sim.shaft_torque_set(l.item, t_avg + l.damp * wb);
            if track_power_bond {
                motor_bonds.push((l.clone(), w0, wb, t_avg));
            }
        }
    }
    let ops_now = thermostat_ops_total(&rt.circuit);
    if ops_now > rt.last_thermostat_ops {
        mr.events_localized += ops_now - rt.last_thermostat_ops;
        rt.last_thermostat_ops = ops_now;
        *step_event = true;
    }
}

/// Outcome of a Wave B parallel lumped thermal network solve thread.
enum WaveBThermalOut {
    Ok,
    FallbackFrom(usize),
    Err(String),
}

impl Built {
    /// State (angle counted from the start, speed, acceleration) of the shaft of a link relative to its housing.
    fn link_state(&mut self, l: &MotorLink) -> [f64; 3] {
        link_state_sim(&mut self.sim, l)
    }

    /// One step of all physics: the circuit over the step (with the shaft state of the motors read back from
    /// Chrono: the machines are re-synchronized with the shaft angle and speed at the start of every step), the
    /// resulting motor torques applied to the shafts, then Chrono.
    ///
    /// The motor torque over the step is T_em(ω̂) with the extrapolated speed ω̂ of the circuit. For a machine
    /// with the electromagnetic damping c = −dT/dω (back-EMF: k²/R_a of a DC motor) the explicit exchange is
    /// stable only for Δt < J/c. The damping is therefore also held implicitly by a damper c between the shaft
    /// and its reaction shaft (made in [`crate::circuit::link::build`]), and the torque applied from here is
    /// T_em(ω̂) + c·ω̄, with ω̄ the mean of the extrapolated speed over the step: the damper then removes c·ω(t),
    /// and the net torque is T_em(ω̂) + c·(ω̄ − ω(t)), which equals T_em at ω̄ = ω for any c, while the part
    /// −c·ω(t) is integrated implicitly by Chrono.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        self.step_inner(dt, false, |_, _| {}, None)
    }

    /// Like [`Built::step`], recording Wave A / Wave B overlap counters in `stats`.
    pub(crate) fn step_with_stats(&mut self, dt: f64, stats: &mut WaveStats) -> Result<(), String> {
        self.step_inner(dt, false, |_, _| {}, Some(stats))
    }

    /// True if any active physics domain requires a strictly constant macro time step
    /// (hydraulic Method-of-Characteristics wave pipes or Chrono::FSI-TDPF wave hydrodynamics).
    pub fn has_fixed_grid_domain(&self) -> bool {
        self.hyd.as_ref().is_some_and(|h| !h.net.moc.is_empty()) || self.hydro.is_some()
    }

    /// Signed temperature margin `T - T_thresh` [K] closest to zero across all `el_thermostat`
    /// elements in the circuit (switches when the margin crosses 0).
    pub fn thermostat_guard_margin(&self) -> Option<f64> {
        let rt = self.circuit.as_ref()?;
        let mut best: Option<f64> = None;
        for e in &rt.circuit.elems {
            if let Kind::R { heat: Some(h), .. } = &e.kind
                && let Some(hy) = &h.hyst
            {
                let m = if hy.open_on_rise {
                    if hy.closed {
                        Some(h.t - hy.t_hi)
                    } else if !hy.latch {
                        Some(h.t - hy.t_lo)
                    } else {
                        None
                    }
                } else if !hy.closed {
                    Some(h.t - hy.t_hi)
                } else {
                    Some(h.t - hy.t_lo)
                };
                if let Some(v) = m
                    && v.is_finite()
                    && best.is_none_or(|b| v.abs() < b.abs())
                {
                    best = Some(v);
                }
            }
        }
        best
    }

    /// Linear secant time-to-crossing estimate [s] for any `el_thermostat` temperature approaching
    /// its active threshold `T_hi` or `T_lo`.
    pub fn thermostat_time_estimate(&self) -> Option<f64> {
        let rt = self.circuit.as_ref()?;
        let (g0, g1) = (rt.prev_thermostat_margin?, rt.last_thermostat_margin?);
        if rt.last_thermostat_dt <= 1e-15 {
            return None;
        }
        let dg_dt = (g1 - g0) / rt.last_thermostat_dt;
        if g1 * dg_dt < 0.0 && dg_dt.abs() > 1e-15 {
            let dt_c = -g1 / dg_dt;
            (dt_c.is_finite() && dt_c > 0.0).then_some(dt_c)
        } else {
            None
        }
    }

    /// Arms a one-step ZOH order-drop on all interface extrapolators after a discrete event
    /// or energy-residual excursion.
    fn arm_zoh_order_drop(&mut self) {
        if let Some(rt) = self.circuit.as_mut() {
            for h in &mut rt.motor_omega_hist {
                h.mark_event();
            }
        }
    }

    /// Like [`Built::step`], invoking `on_substep(self, t_sub)` after each intermediate mechanics substep
    /// (`k + 1 < n`) when `Study::substeps.mech_dt < dt` and strong CFD–Chrono sub-iteration coupling is inactive
    /// (strong coupling uses state save/restore sub-iterations, so rejected iterations are never sampled).
    pub(crate) fn step_with<F>(&mut self, dt: f64, on_substep: F) -> Result<(), String>
    where
        F: FnMut(&mut Self, f64),
    {
        self.step_inner(dt, true, on_substep, None)
    }

    /// Sequential execution of the Wave-A pre-Chrono domains still resident on `self`
    /// (`circuit` if not overlapped, `mag`, `gas`, non-strong `cfd`, `sph` if not overlapped,
    /// `mpm`, `refrig`, `hyd`).
    #[allow(clippy::too_many_arguments)]
    fn step_wave_a_remaining(
        &mut self,
        t0: f64,
        dt: f64,
        strong: bool,
        thermal_will_run: bool,
        track_power_bond: bool,
        motor_bonds: &mut Vec<(MotorLink, f64, f64, f64)>,
        step_event: &mut bool,
        async_cfd_pending: &mut Option<(f64, f64)>,
    ) -> Result<(), String> {
        if let Some(mut rt) = self.circuit.take() {
            let t0_c = rt.circuit.t;
            if let Some(mag) = self.mag.as_mut() {
                mag.prepare_circuit_ports(t0_c, dt, &mut rt.circuit, &mut self.sim)?;
            }
            let (w_bar, w_start) = prepare_circuit_motors(&mut self.sim, &mut rt, dt, self.substeps.any_active());
            let r = rt.circuit.advance(dt);
            if r.is_ok() {
                finish_circuit_scatter(
                    &mut self.sim,
                    &mut self.log,
                    &mut self.mr,
                    &mut rt,
                    dt,
                    w_bar,
                    w_start,
                    track_power_bond,
                    motor_bonds,
                    step_event,
                );
            }
            self.circuit = Some(rt);
            r?;
        }
        if let Some(mut mag) = self.mag.take() {
            let sched = MultiRateSchedule::plan(t0, dt, self.substeps.mag_dt, &mut self.mr.mag_acc);
            let r = match sched {
                MultiRateSchedule::Skip => Ok(()),
                MultiRateSchedule::Run {
                    t_start,
                    dt_sub,
                    n,
                    is_coarse,
                } => {
                    let mut res = Ok(());
                    for k in 0..n {
                        let t_sub = t_start + k as f64 * dt_sub;
                        res = mag.step_transient(t_sub, dt_sub, &mut self.sim, self.circuit.as_ref().map(|r| &r.circuit));
                        if res.is_err() {
                            break;
                        }
                        mag.commit_step(dt_sub);
                    }
                    if res.is_ok()
                        && let Some(th) = self.thermal.as_mut()
                    {
                        let dt_heat = if is_coarse { dt_sub } else { dt };
                        mag.push_heat_to_thermal(th, dt_heat);
                    }
                    res
                }
            };
            self.mag = Some(mag);
            r?;
        }
        let gas_sched = MultiRateSchedule::plan(t0, dt, self.substeps.gas_dt, &mut self.mr.gas_acc);
        gas_sched.for_each(|_, _, _, dt_sub, _| self.gas_step(dt_sub))?;

        // strong CFD–Chrono coupling: the sub-iterations take the CFD calls and the Chrono step together.
        // Weakly coupled GPU LBM with added-mass ratio < 0.8 can overlap asynchronously with CPU Chrono substeps.
        if !strong {
            let try_async = self.substeps.use_async_cfd()
                && self.cfd.as_ref().is_some_and(|c| c.can_pipeline_async() && c.max_added_mass_ratio() < 0.8);
            match MultiRateSchedule::plan_start_immediate(
                t0,
                dt,
                self.substeps.cfd_dt,
                &mut self.mr.cfd_acc,
                &mut self.mr.cfd_started,
            ) {
                MultiRateSchedule::Skip => {
                    if let Some(cfd) = self.cfd.as_mut() {
                        let mech_dt = self.substeps.mech_dt;
                        let dt_drag = if MultiRateSchedule::is_substep(dt, mech_dt) {
                            dt / MultiRateSchedule::sub_count(dt, mech_dt) as f64
                        } else {
                            dt
                        };
                        cfd.refresh_cloud_drag(&mut self.sim, dt_drag);
                    }
                }
                MultiRateSchedule::Run {
                    t_start,
                    dt_sub,
                    n: 1,
                    ..
                } => {
                    let started = if try_async
                        && let Some(cfd) = self.cfd.as_mut()
                    {
                        cfd.begin_async_step(&mut self.sim, t_start, dt_sub)?
                    } else {
                        false
                    };
                    if started {
                        *async_cfd_pending = Some((t_start + dt_sub, dt_sub));
                    } else {
                        self.cfd_step(t_start, dt_sub)?;
                    }
                }
                MultiRateSchedule::Run {
                    t_start,
                    dt_sub,
                    n,
                    ..
                } => {
                    for k in 0..n {
                        self.cfd_step(t_start + k as f64 * dt_sub, dt_sub)?;
                    }
                }
            }
        }
        self.sph_step(t0, dt)?;
        self.mpm_step(dt)?;

        let refrig_sched = MultiRateSchedule::plan(t0, dt, self.substeps.refrig_dt, &mut self.mr.refrig_acc);
        refrig_sched.for_each(|k, n, t_sub, dt_sub, is_coarse| {
            let publish = is_coarse || (k + 1 == n && thermal_will_run);
            self.refrig_step_publish(t_sub, dt_sub, publish)
        })?;

        let hyd_dt = self.substeps.hyd_dt;
        let hyd_override = self.has_fixed_grid_domain()
            && self.hyd.is_some()
            && hyd_dt > 0.0
            && (MultiRateSchedule::is_substep(dt, hyd_dt) || MultiRateSchedule::is_superstep(dt, hyd_dt));
        if hyd_override && !self.log.iter().any(|s| s.contains("hydraulic multi-rate step overridden")) {
            self.log.push(format!(
                "note: hydraulic multi-rate step overridden ({} s -> {} s): fixed-grid domain (MOC wave pipes / TDPF) requires the constant study step",
                crate::model::fmt_num(hyd_dt),
                crate::model::fmt_num(dt),
            ));
        }
        let effective_hyd_dt = if hyd_override { 0.0 } else { hyd_dt };
        let hyd_sched = MultiRateSchedule::plan(t0, dt, effective_hyd_dt, &mut self.mr.hyd_acc);
        hyd_sched.for_each(|k, n, t_sub, dt_sub, is_coarse| {
            let publish = is_coarse || (k + 1 == n && thermal_will_run);
            self.hyd_step_publish(t_sub, dt_sub, publish)
        })?;

        Ok(())
    }

    fn step_inner<F>(
        &mut self,
        dt: f64,
        has_substep_observer: bool,
        on_substep: F,
        mut stats: Option<&mut WaveStats>,
    ) -> Result<(), String>
    where
        F: FnMut(&mut Self, f64),
    {
        let t0 = self.sim.time();
        let mut step_event = false;
        let n_term_before = self.sim.newton_terminated();

        let run_control = MultiRateSchedule::plan_coarse_only(
            dt,
            self.substeps.control_dt,
            &mut self.mr.control_acc,
            &mut self.mr.control_started,
        );
        if run_control
            && let Some(mut ctl) = self.control.take()
        {
            let r = ctl.step(self, t0);
            let fired = ctl.take_fired_transitions();
            self.control = Some(ctl);
            if fired > 0 {
                self.mr.events_localized += fired;
                step_event = true;
                self.arm_zoh_order_drop();
            }
            r?;
        }

        // Snapshot motor shaft predictions for post-step Sadjina (2017) power-bond residual check.
        let mut motor_bonds: Vec<(MotorLink, f64, f64, f64)> = Vec::new();
        let track_power_bond = self.substeps.use_power_bond();

        let thermal_dt = self.substeps.thermal_dt;
        let thermal_coarse = MultiRateSchedule::is_superstep(dt, thermal_dt);
        let thermal_sub = MultiRateSchedule::is_substep(dt, thermal_dt);
        let thermal_will_run = self.thermal.is_some() && MultiRateSchedule::will_run(dt, thermal_dt, self.mr.thermal_acc);

        let strong = self.cfd_strong();
        let mut async_cfd_pending: Option<(f64, f64)> = None;

        // -----------------------------------------------------------------------------------------
        // Wave A (Disjoint Pre-Chrono Domains — Bit-Identical Parallel DAG)
        //
        // All Wave-A domains sample Chrono kinematics and ThermalNet temperatures at `t0` (read-only
        // until Chrono and Thermal step in Wave B) and write to disjoint per-domain Chrono load
        // functions / shaft torque items / `thermal.ext` slots. Pure-Rust solves (`circuit.advance`
        // when `mag` is absent, and `sph.solve_step`) are gathered at `t0`, overlapped via
        // `std::thread::scope` under `thread_budget()`, and scattered deterministically after join.
        // -----------------------------------------------------------------------------------------
        let budget = crate::run::thread_budget();
        let has_circuit = self.circuit.is_some();
        let has_mag = self.mag.is_some();
        let has_gas = self.gas.is_some() || self.valvetrain.is_some();
        let has_cfd_a = !strong && self.cfd.is_some();
        let has_sph = self.sph.is_some();
        let has_mpm = self.mpm.is_some();
        let has_refrig = self.refrig.is_some();
        let has_hyd = self.hyd.is_some();
        let has_other_peers = has_gas || has_cfd_a || has_mpm || has_refrig || has_hyd;

        let hyd_uses_circuit = self.hyd.as_ref().is_some_and(|h| h.has_circuit_coupling());
        let overlap_sph = has_sph && (has_circuit || has_mag || has_other_peers) && budget >= 2;
        let overlap_circuit = has_circuit
            && !has_mag
            && !hyd_uses_circuit
            && (has_sph || has_other_peers)
            && budget >= 2
            && (!overlap_sph || !has_other_peers || budget >= 3);

        let mut circ_taken: Option<CircuitRt> = None;
        let mut circ_w_bar: Vec<f64> = Vec::new();
        let mut circ_w_start: Vec<f64> = Vec::new();
        if overlap_circuit
            && let Some(mut rt) = self.circuit.take()
        {
            let (wb, ws) = prepare_circuit_motors(&mut self.sim, &mut rt, dt, self.substeps.any_active());
            circ_w_bar = wb;
            circ_w_start = ws;
            circ_taken = Some(rt);
        }

        let mut sph_taken: Option<crate::sph::link::SphRt> = None;
        let mut sph_field = false;
        if overlap_sph
            && let Some(mut sph_rt) = self.sph.take()
        {
            sph_field = sph_rt.prepare_step(&mut self.sim, self.thermal.as_ref(), t0, dt);
            sph_taken = Some(sph_rt);
        }

        let mut circ_res: Result<(), String> = Ok(());
        let mut main_res: Result<(), String> = Ok(());
        let mut sph_panic: Option<String> = None;

        if overlap_sph || overlap_circuit {
            if let Some(st) = stats.as_deref_mut() {
                st.wave_a_overlaps += 1;
            }
            let sph_budget = if has_mag {
                (budget / 2).max(1)
            } else if overlap_circuit && has_other_peers {
                budget.saturating_sub(2).max(1)
            } else {
                budget.saturating_sub(1).max(1)
            };
            let main_budget = if has_mag { (budget - sph_budget).max(1) } else { 1 };
            let run_circ_on_main = overlap_circuit && !has_other_peers;

            std::thread::scope(|s| {
                let sph_h = sph_taken.as_mut().map(|sph_rt| {
                    s.spawn(move || {
                        crate::run::with_thread_budget(Some(sph_budget), || sph_rt.solve_step(dt));
                    })
                });

                if run_circ_on_main {
                    if let Some(circ_rt) = circ_taken.as_mut() {
                        circ_res = circ_rt.circuit.advance(dt);
                    }
                } else {
                    let circ_h = circ_taken
                        .as_mut()
                        .map(|circ_rt| s.spawn(move || circ_rt.circuit.advance(dt)));
                    main_res = crate::run::with_thread_budget(Some(main_budget), || {
                        self.step_wave_a_remaining(
                            t0,
                            dt,
                            strong,
                            thermal_will_run,
                            track_power_bond,
                            &mut motor_bonds,
                            &mut step_event,
                            &mut async_cfd_pending,
                        )
                    });
                    if let Some(h) = circ_h {
                        circ_res = h.join().unwrap_or_else(|_| Err("circuit Wave A thread panicked".into()));
                    }
                }

                if let Some(h) = sph_h
                    && h.join().is_err()
                {
                    sph_panic = Some("SPH Wave A thread panicked".into());
                }
            });
        } else {
            main_res = self.step_wave_a_remaining(
                t0,
                dt,
                strong,
                thermal_will_run,
                track_power_bond,
                &mut motor_bonds,
                &mut step_event,
                &mut async_cfd_pending,
            );
        }

        // Deterministic Wave-A scatter after join barrier.
        if let Some(mut circ_rt) = circ_taken {
            if circ_res.is_ok() {
                finish_circuit_scatter(
                    &mut self.sim,
                    &mut self.log,
                    &mut self.mr,
                    &mut circ_rt,
                    dt,
                    circ_w_bar,
                    circ_w_start,
                    track_power_bond,
                    &mut motor_bonds,
                    &mut step_event,
                );
            }
            self.circuit = Some(circ_rt);
        }
        if let Some(mut sph_rt) = sph_taken {
            if circ_res.is_ok() && main_res.is_ok() && sph_panic.is_none() {
                sph_rt.finish_step(&mut self.sim, self.thermal.as_mut(), t0, dt, sph_field);
            }
            self.sph = Some(sph_rt);
        }
        circ_res?;
        main_res?;
        if let Some(e) = sph_panic {
            return Err(e);
        }

        if let Some(rom) = self.rom.as_mut() {
            rom.before(&mut self.sim, self.thermal.as_mut(), dt)?;
        }
        let mut thermal_dt_run: Option<f64> = None;
        if self.thermal.is_some() {
            if thermal_coarse {
                if let MultiRateSchedule::Run {
                    t_start,
                    dt_sub: dt_th,
                    ..
                } = MultiRateSchedule::plan(t0, dt, thermal_dt, &mut self.mr.thermal_acc)
                {
                    thermal_dt_run = Some(dt_th);
                    if let Some(th) = self.thermal.as_mut() {
                        th.before(&mut self.sim, self.circuit.as_mut().map(|r| &mut r.circuit), t_start, dt_th);
                    }
                }
            } else {
                thermal_dt_run = Some(dt);
                if let Some(th) = self.thermal.as_mut() {
                    th.before(&mut self.sim, self.circuit.as_mut().map(|r| &mut r.circuit), t0, dt);
                }
            }
        }

        // -----------------------------------------------------------------------------------------
        // Wave B (Lumped Thermal || Chrono Mechanics — Bit-Identical Parallel DAG)
        //
        // When `thermal` has no Chrono FE surfaces (`surfs.is_empty()`), no external-solver `ext`
        // accumulators, and no attached circuit elements (`attach.is_empty()`), its fixed-step
        // backward-Euler solve (`th.solve` + `l.e += l.q * dt_sub` + `th.outputs`) never touches
        // `self.sim` or `self.circuit`, so it runs concurrently with `chrono_step_with` via
        // `std::thread::scope`. Post-join refreshes (`mag.pull_temp_from_thermal`, circuit collect)
        // execute deterministically after the join barrier.
        // -----------------------------------------------------------------------------------------
        let can_wave_b = thermal_dt_run.is_some()
            && !strong
            && !has_substep_observer
            && !self.substeps.use_adaptive_thermal()
            && budget >= 2
            && self.thermal.as_ref().is_some_and(|th| {
                !th.pure && th.surfs.is_empty() && th.ext.is_empty() && th.attach.is_empty()
            });

        if can_wave_b {
            if let Some(st) = stats.as_deref_mut() {
                st.wave_b_overlaps += 1;
            }
            let dt_th = thermal_dt_run.unwrap();
            let (n_th, dt_sub_th) = if thermal_sub {
                let n = MultiRateSchedule::sub_count(dt, thermal_dt);
                (n, dt_th / n as f64)
            } else {
                (1usize, dt_th)
            };
            let mut th = self.thermal.take().unwrap();
            let (chrono_res, th_out) = std::thread::scope(|s| {
                let th_handle = s.spawn(|| -> WaveBThermalOut {
                    for k in 0..n_th {
                        let t_sub = if thermal_sub {
                            t0 + (k + 1) as f64 * dt_sub_th
                        } else {
                            t0 + dt
                        };
                        match th.solve(t_sub, Some(dt_sub_th)) {
                            Ok(()) => {
                                th.t = t_sub;
                                for l in th.links.iter_mut() {
                                    l.e += l.q * dt_sub_th;
                                }
                                th.outputs();
                            }
                            Err(err) if dt_sub_th > 1e-6 && !err.contains("reaches ") => {
                                return WaveBThermalOut::FallbackFrom(k);
                            }
                            Err(err) => return WaveBThermalOut::Err(err),
                        }
                    }
                    WaveBThermalOut::Ok
                });
                let c_res = self.chrono_step_with(dt, on_substep);
                let t_out = th_handle
                    .join()
                    .unwrap_or_else(|_| WaveBThermalOut::Err("thermal Wave B thread panicked".into()));
                (c_res, t_out)
            });
            self.thermal = Some(th);
            chrono_res?;
            if let Some((t_cfd1, dt_cfd)) = async_cfd_pending {
                if let Some(cfd) = self.cfd.as_mut() {
                    cfd.finish_async_step(&mut self.sim, t_cfd1, dt_cfd)?;
                }
                self.mr.async_cfd_steps += 1;
            }
            match th_out {
                WaveBThermalOut::Ok => {}
                WaveBThermalOut::FallbackFrom(k0) => {
                    if let Some(th) = self.thermal.as_mut() {
                        for k in k0..n_th {
                            let t_sub = if thermal_sub {
                                t0 + (k + 1) as f64 * dt_sub_th
                            } else {
                                t0 + dt
                            };
                            th.after(&mut self.sim, None, t_sub, dt_sub_th)?;
                        }
                    }
                }
                WaveBThermalOut::Err(e) => return Err(e),
            }
            self.mr.thermal_steps_taken += n_th as u64;
            self.mr.thermal_dt_cur = dt_sub_th;
            self.mr.thermal_dt_min = if self.mr.thermal_dt_min <= 0.0 {
                dt_sub_th
            } else {
                self.mr.thermal_dt_min.min(dt_sub_th)
            };
            self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(dt_sub_th);
            if let (Some(th), Some(mag)) = (self.thermal.as_ref(), self.mag.as_mut()) {
                mag.pull_temp_from_thermal(th);
            }
            if let Some(rt) = self.circuit.as_mut() {
                let ops_now = thermostat_ops_total(&rt.circuit);
                if ops_now > rt.last_thermostat_ops {
                    self.mr.events_localized += ops_now - rt.last_thermostat_ops;
                    rt.last_thermostat_ops = ops_now;
                    step_event = true;
                }
                rt.circuit.collect();
            }
        } else {
            if strong {
                self.cfd_coupled_step(t0, dt)?;
            } else {
                self.chrono_step_with(dt, on_substep)?;
            }
            if let Some((t_cfd1, dt_cfd)) = async_cfd_pending {
                if let Some(cfd) = self.cfd.as_mut() {
                    cfd.finish_async_step(&mut self.sim, t_cfd1, dt_cfd)?;
                }
                self.mr.async_cfd_steps += 1;
            }
            if let Some(dt_th) = thermal_dt_run
                && let Some(th) = self.thermal.as_mut()
            {
                if self.substeps.use_adaptive_thermal() {
                    let (dt_tol, _v_imp, _tol_e) = self.substeps.accuracy_tols();
                    if self.mr.thermal_dt_cur <= 0.0 && thermal_dt > 0.0 && thermal_dt < dt_th {
                        self.mr.thermal_dt_cur = thermal_dt;
                    }
                    let (n_sub, min_h, max_h) = th.after_adaptive(
                        &mut self.sim,
                        self.circuit.as_mut().map(|r| &mut r.circuit),
                        t0 + dt,
                        dt_th,
                        dt_tol,
                        &mut self.mr.thermal_dt_cur,
                    )?;
                    self.mr.thermal_steps_taken += n_sub;
                    if min_h > 0.0 {
                        self.mr.thermal_dt_min = if self.mr.thermal_dt_min <= 0.0 {
                            min_h
                        } else {
                            self.mr.thermal_dt_min.min(min_h)
                        };
                    }
                    self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(max_h);
                } else if thermal_sub {
                    let n = MultiRateSchedule::sub_count(dt, thermal_dt);
                    let dt_sub = dt_th / n as f64;
                    for k in 0..n {
                        let t_sub = t0 + (k + 1) as f64 * dt_sub;
                        th.after(&mut self.sim, self.circuit.as_mut().map(|r| &mut r.circuit), t_sub, dt_sub)?;
                    }
                    self.mr.thermal_steps_taken += n as u64;
                    self.mr.thermal_dt_cur = dt_sub;
                    self.mr.thermal_dt_min = if self.mr.thermal_dt_min <= 0.0 {
                        dt_sub
                    } else {
                        self.mr.thermal_dt_min.min(dt_sub)
                    };
                    self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(dt_sub);
                } else {
                    th.after(&mut self.sim, self.circuit.as_mut().map(|r| &mut r.circuit), t0 + dt, dt_th)?;
                    self.mr.thermal_steps_taken += 1;
                    self.mr.thermal_dt_cur = dt_th;
                    self.mr.thermal_dt_min = if self.mr.thermal_dt_min <= 0.0 {
                        dt_th
                    } else {
                        self.mr.thermal_dt_min.min(dt_th)
                    };
                    self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(dt_th);
                }
                if let Some(mag) = self.mag.as_mut() {
                    mag.pull_temp_from_thermal(th);
                }
                // the network pushed the temperatures of the end of the step into the circuit elements: refresh the
                // channels (temperatures, temperature-dependent resistances) so that they belong to the same instant
                if let Some(rt) = self.circuit.as_mut() {
                    let ops_now = thermostat_ops_total(&rt.circuit);
                    if ops_now > rt.last_thermostat_ops {
                        self.mr.events_localized += ops_now - rt.last_thermostat_ops;
                        rt.last_thermostat_ops = ops_now;
                        step_event = true;
                    }
                    rt.circuit.collect();
                }
            }
        }

        // Track el_thermostat temperature margin T - T_hi / T - T_lo when adaptive thermal or AutoAdaptive is active.
        if (self.substeps.use_adaptive_thermal() || self.substeps.mode == crate::model::SteppingMode::AutoAdaptive)
            && self.circuit.is_some()
        {
            let margin_now = self.thermostat_guard_margin();
            if let Some(rt) = self.circuit.as_mut() {
                rt.prev_thermostat_margin = rt.last_thermostat_margin;
                rt.last_thermostat_margin = margin_now;
                rt.last_thermostat_dt = dt;
            }
        }
        if let Some(rom) = self.rom.as_mut() {
            rom.after(&mut self.sim, self.thermal.as_ref(), dt)?;
        }
        // Sadjina (2017) power-bond energy residual monitor across CFD, thermal, and motor ports.
        if track_power_bond {
            let mut de_bond = 0.0_f64;
            let mut e_transfer = 0.0_f64;
            if let Some(cfd) = self.cfd.as_ref() {
                let (es_c, de_c) = cfd.power_bond_work(dt);
                if de_c.is_finite() && es_c.is_finite() {
                    de_bond += de_c.abs();
                    e_transfer += es_c.abs();
                }
            }
            if let Some(th) = self.thermal.as_ref() {
                let (de_t, es_t) = th.coupling_power_bond();
                if de_t.is_finite() && es_t.is_finite() {
                    de_bond += de_t.abs();
                    e_transfer += es_t.abs();
                }
            }
            for (l, w0, wb, t_avg) in motor_bonds {
                let w1 = self.link_state(&l)[1];
                let w_mid = 0.5 * (w0 + w1);
                de_bond += (t_avg * (w_mid - wb) * dt).abs();
                e_transfer += (t_avg * w_mid * dt).abs();
            }
            let eps_e = if de_bond > 1e-12 || e_transfer > 1e-12 {
                de_bond / e_transfer.max(1e-6)
            } else {
                0.0
            };
            if eps_e.is_finite() {
                self.mr.power_bond_max_eps = self.mr.power_bond_max_eps.max(eps_e);
                let (_dt_tol, _v_imp, tol_e) = self.substeps.accuracy_tols();
                if eps_e > tol_e {
                    step_event = true;
                    if eps_e > 5.0 * tol_e {
                        let n_warn = self.log.iter().filter(|s| s.contains("power-bond residual")).count();
                        if n_warn < 5 {
                            self.log.push(format!(
                                "warning: power-bond residual eps_E = {eps_e:.3e} exceeds 5x tolerance ({:.3e}) at t = {:.4} s: dropping interface extrapolation to ZOH (consider reducing Study dt or tightening accuracy preset)",
                                5.0 * tol_e,
                                t0 + dt
                            ));
                        }
                    }
                }
            }
        }
        if self.sim.newton_terminated() > n_term_before {
            step_event = true;
        }
        if step_event {
            self.arm_zoh_order_drop();
        }
        Ok(())
    }

    /// One step of the Chrono system: with water forces when the model has hydrodynamic bodies, then the Chrono::Sensor
    /// sensors are updated at the new time.
    ///
    /// - **Fixed / TDPF mode** (`!self.substeps.use_adaptive_mech()` or `self.hydro.is_some()`):
    ///   Preserves the exact fixed-cadence substepping schedule (`n = ceil(dt / mech_dt)`, `dt_sub = dt / n`).
    ///   HydroChrono TDPF radiation convolution requires an exact constant `dt_sub == HydroRt::dt` and therefore
    ///   never adapts or hibernates.
    /// - **Adaptive mechanics mode** (`self.substeps.use_adaptive_mech()` and `self.hydro.is_none()`):
    ///   Uses activity-aware gating (new-contact onset, active normal closing speed `v_n > v_imp`, conservative
    ///   broadphase time-to-impact `t_TOI < 2 * dt_cur`, and J2 plastic strain increment `d_peeq > 1e-6`),
    ///   hysteretic 3-step quiet dwell coarsening onto [`MECH_STEP_LADDER`], modified-Newton frozen-Jacobian reuse,
    ///   and FEA/contact quiescence hibernation with exact analytical coasting (`pos += v*dt`,
    ///   `q = exp(0.5*w*dt)*q`) when provably safe.
    pub(crate) fn chrono_step_with<F>(&mut self, dt: f64, mut on_substep: F) -> Result<(), String>
    where
        F: FnMut(&mut Self, f64),
    {
        // Fixed-cadence path: bit-identical for SteppingMode::Fixed and mandatory for TDPF hydrodynamics.
        if !self.substeps.use_adaptive_mech() || self.hydro.is_some() {
            let mut mech_dt = self.substeps.mech_dt;
            // When explicitly-coupled tendons / mimic joints / hydroelastic contacts require a
            // smaller stability step (e.g. low inertia or high stiffness) and TDPF does not lock
            // the step size, substep automatically up to 64 substeps per macro step.
            if self.hydro.is_none() {
                let mut explicit_dt = self.tendon.as_ref().and_then(|td| td.max_stable_dt());
                if let Some(he_dt) = self.hydroelastic.as_ref().and_then(|he| he.max_stable_dt()) {
                    explicit_dt = Some(explicit_dt.map_or(he_dt, |d| d.min(he_dt)));
                }
                if let Some(ex_dt) = explicit_dt {
                    let ex_dt_capped = ex_dt.max(dt / 64.0);
                    mech_dt = if mech_dt > 0.0 { mech_dt.min(ex_dt_capped) } else { ex_dt_capped };
                }
            }
            // Step VBD once per macro step (VBD runs its own internal substeps and holds its
            // reaction wrenches on Chrono bodies via ChFunctionConst across mechanics substeps).
            if let Some(vb) = self.vbd.as_mut() {
                vb.pre_step(&mut self.sim, dt)?;
            }
            if MultiRateSchedule::is_substep(dt, mech_dt) {
                let n = MultiRateSchedule::sub_count(dt, mech_dt);
                let dt_sub = dt / n as f64;
                for k in 0..n {
                    if k > 0
                        && let Some(cfd) = self.cfd.as_mut()
                    {
                        cfd.refresh_cloud_drag(&mut self.sim, dt_sub);
                    }
                    if let Some(td) = self.tendon.as_mut() {
                        td.pre_step(&mut self.sim, dt_sub)?;
                    }
                    if let Some(he) = self.hydroelastic.as_mut() {
                        he.pre_step(&mut self.sim, dt_sub)?;
                    }
                    match self.hydro.as_mut() {
                        Some(h) => h.step(&mut self.sim, dt_sub)?,
                        None => self.sim.step(dt_sub)?,
                    }
                    self.mr.mech_steps_taken += 1;
                    self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt_sub);
                    self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt_sub);
                    if k + 1 < n {
                        let t_sub = self.sim.time();
                        on_substep(self, t_sub);
                    }
                }
            } else {
                if let Some(td) = self.tendon.as_mut() {
                    td.pre_step(&mut self.sim, dt)?;
                }
                if let Some(he) = self.hydroelastic.as_mut() {
                    he.pre_step(&mut self.sim, dt)?;
                }
                match self.hydro.as_mut() {
                    Some(h) => h.step(&mut self.sim, dt)?,
                    None => self.sim.step(dt)?,
                }
                self.mr.mech_steps_taken += 1;
                self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt);
                self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt);
            }
            if let Some(s) = self.sensors.as_mut() {
                s.update(&mut self.sim)?;
            }
            if let Some(td) = self.tendon.as_mut() {
                td.post_step(&mut self.sim)?;
            }
            if let Some(he) = self.hydroelastic.as_mut() {
                he.post_step(&mut self.sim)?;
            }
            if let Some(vb) = self.vbd.as_mut() {
                vb.post_step(&mut self.sim)?;
            }
            return Ok(());
        }

        // Event-driven & activity-aware adaptive mechanics stepping (non-TDPF).
        if !(dt > 0.0 && dt.is_finite()) {
            return Ok(());
        }
        let mut dt_coarse = dt;
        if let Some(td_dt) = self.tendon.as_ref().and_then(|td| td.max_stable_dt()) {
            dt_coarse = dt_coarse.min(td_dt.max(dt / 64.0));
        }
        if let Some(he_dt) = self.hydroelastic.as_ref().and_then(|he| he.max_stable_dt()) {
            dt_coarse = dt_coarse.min(he_dt.max(dt / 64.0));
        }
        let dt_floor = 5e-4_f64.min(dt_coarse);
        let dt_fine = if self.substeps.mech_dt > 0.0 {
            self.substeps.mech_dt.clamp(1e-12_f64.min(dt_coarse), dt_coarse)
        } else {
            (dt_coarse * 0.2).clamp(dt_floor, dt_coarse)
        };
        let (_dt_tol_k, v_imp, _eps_e) = self.substeps.accuracy_tols();

        if !self.mr.mech_dt_cur.is_finite() || self.mr.mech_dt_cur <= 0.0 {
            self.sim.set_auto_jacobian(true);
            self.sim.set_step_control(true);
            self.sim.set_sleeping(true, 1e-3, 1e-3, 0.25);
            self.mr.mech_dt_cur = snap_ladder_floor(dt_fine, dt_fine, dt_coarse);
        } else {
            self.mr.mech_dt_cur = snap_ladder_floor(self.mr.mech_dt_cur.clamp(dt_fine, dt_coarse), dt_fine, dt_coarse);
        }

        let can_hib = self.sim.can_hibernate_mech();
        let has_active_external_load = self.cfd.is_some()
            || self.mpm.is_some()
            || self.tendon.is_some()
            || self.hydroelastic.is_some()
            || self.vbd.is_some()
            || !self.live_controls.is_empty()
            || !self.live_vehicles.is_empty();

        // Step VBD once per macro step before adaptive mechanics substepping.
        if let Some(vb) = self.vbd.as_mut() {
            vb.pre_step(&mut self.sim, dt)?;
        }

        let mut dt_rem = dt;
        let mut sub_iter: usize = 0;

        while dt_rem > 1e-12 {
            let act = self.sim.activity_probe();

            // 1. FEA + contact quiescence hibernation & analytical coasting.
            // Require >= 3 consecutive quiet steps before entering hibernation so an elastic
            // oscillation turnaround (v = 0 momentarily) never triggers false dormancy.
            let quiescent = act.n_contacts == 0
                && act.broadphase_min_toi > 2.0 * dt_rem
                && act.ke_fe < 1e-7
                && act.max_plastic_inc == 0.0
                && act.fe_has_thermal == 0;
            if can_hib
                && !has_active_external_load
                && quiescent
                && (self.mr.mech_hibernating || self.mr.mech_quiet_steps >= 3)
            {
                self.sim.coast_step(dt_rem)?;
                self.mr.mech_hibernating = true;
                self.mr.mech_hibernated_time += dt_rem;
                self.mr.last_contacts = 0;
                break;
            }
            self.mr.mech_hibernating = false;

            // 2. Contact-proximity (TOI), normal closing speed, and J2 plasticity gating.
            let contact_onset = act.n_contacts > self.mr.last_contacts;
            let active_impact = contact_onset
                || act.max_v_contact_normal > v_imp
                || act.broadphase_min_toi < 2.0 * self.mr.mech_dt_cur
                || act.max_plastic_inc > 1e-6;

            if active_impact {
                self.mr.mech_dt_cur = snap_ladder_floor(dt_fine, dt_fine, dt_coarse);
                self.mr.mech_quiet_steps = 0;
            } else if act.max_v_contact_normal <= 0.5 * v_imp {
                self.mr.mech_quiet_steps = self.mr.mech_quiet_steps.saturating_add(1);
                if self.mr.mech_quiet_steps >= 3 && self.mr.mech_quiet_steps.is_multiple_of(3) {
                    let next_h = next_ladder_up(self.mr.mech_dt_cur, dt_fine, dt_coarse);
                    if next_h > self.mr.mech_dt_cur * (1.0 + 1e-9) && act.broadphase_min_toi > 2.0 * next_h {
                        self.mr.mech_dt_cur = next_h;
                    }
                }
            } else {
                self.mr.mech_quiet_steps = 0;
            }

            // 3. Choose substep size with anti-sliver split to avoid tiny trailing fragments.
            let mut h = self.mr.mech_dt_cur.min(dt_rem);
            if dt_rem - h > 1e-12 && dt_rem - h < 0.25 * h {
                h = 0.5 * dt_rem;
            }
            sub_iter += 1;
            if sub_iter >= 10_000 {
                h = dt_rem;
            }

            if sub_iter > 1
                && let Some(cfd) = self.cfd.as_mut()
            {
                cfd.refresh_cloud_drag(&mut self.sim, h);
            }

            if let Some(td) = self.tendon.as_mut() {
                td.pre_step(&mut self.sim, h)?;
            }
            if let Some(he) = self.hydroelastic.as_mut() {
                he.pre_step(&mut self.sim, h)?;
            }
            let term_before = self.sim.newton_terminated();
            self.sim.step(h)?;
            let term_after = self.sim.newton_terminated();

            self.mr.mech_steps_taken += 1;
            self.mr.mech_dt_min = self.mr.mech_dt_min.min(h);
            self.mr.mech_dt_max = self.mr.mech_dt_max.max(h);

            self.mr.last_contacts = self.sim.num_contacts() as u64;
            let (tot_steps, tot_facts) = self.sim.lu_stats();
            self.mr.lu_fact_saved = tot_steps.saturating_sub(tot_facts);

            if term_after > term_before && h > dt_fine * 1.01 {
                self.mr.mech_dt_cur = snap_ladder_floor((0.5 * h).max(dt_fine), dt_fine, dt_coarse);
                self.mr.mech_quiet_steps = 0;
            }

            dt_rem -= h;
            if dt_rem > 1e-12 {
                let t_sub = self.sim.time();
                on_substep(self, t_sub);
            }
        }

        if let Some(s) = self.sensors.as_mut() {
            s.update(&mut self.sim)?;
        }
        if let Some(td) = self.tendon.as_mut() {
            td.post_step(&mut self.sim)?;
        }
        if let Some(he) = self.hydroelastic.as_mut() {
            he.post_step(&mut self.sim)?;
        }
        if let Some(vb) = self.vbd.as_mut() {
            vb.post_step(&mut self.sim)?;
        }
        Ok(())
    }

    /// Static study: DC operating point of the circuit coupled to the heat network (fixed point: Joule and Peltier
    /// heat of the operating point → steady temperatures → temperature-dependent resistances → operating point),
    /// then the static equilibrium of the Chrono system.
    pub fn do_static(&mut self, nonlinear: bool) -> Result<(), String> {
        if let Some(rom) = self.rom.as_mut() {
            rom.prepare_static(&mut self.sim, self.thermal.as_mut())?;
        }
        self.static_fields()?;
        if let Some(rom) = self.rom.as_mut() {
            rom.finish_static(&mut self.sim, self.thermal.as_ref());
        }
        if let Some(rt) = self.circuit.as_ref() {
            push_electrodes(&mut self.sim, rt);
        }
        if let Some(mut mag) = self.mag.take() {
            let r = if let Some(rt) = self.circuit.as_ref() {
                mag.solve_static_with_circuit(&rt.circuit, &mut self.sim)
            } else {
                mag.solve_static(0.0).and_then(|_| {
                    mag.push_forces_to_chrono(&mut self.sim)?;
                    mag.collect_channels();
                    Ok(())
                })
            };
            self.mag = Some(mag);
            r?;
        }
        if self.circuit.as_ref().is_some_and(|rt| rt.pure) {
            return Ok(());
        }
        if let Some(rt) = self.circuit.as_ref() {
            for l in &rt.links {
                let te = match &rt.circuit.elems[l.elem].kind {
                    Kind::Dcm(m) => m.k * m.i,
                    Kind::Pmsm(m) => m.te,
                    Kind::Im(m) => m.te,
                    Kind::Solenoid(s) => s.eval.f_em,
                    _ => 0.0,
                };
                self.sim.shaft_torque_set(l.item, te);
            }
        }
        if self.thermal.as_ref().is_some_and(|t| t.pure)
            || self.refrig.as_ref().is_some_and(|r| r.pure)
            || self.hyd.as_ref().is_some_and(|h| h.pure)
            || self.mag.as_ref().is_some_and(|m| m.pure)
        {
            return Ok(());
        }
        self.sim.do_static(nonlinear)
    }

    /// Operating point of the circuit, heat network and refrigerant loops of a Static study.
    ///
    /// Without a circuit: the steady states of the refrigerant loops and the heat network. With one, the coupling
    /// through the dissipated heat and the temperature-dependent resistances is a fixed point, iterated until the
    /// largest change of a temperature [K] and of the node voltages are below the tolerance: DC operating point
    /// → heat of every dissipating element (Joule, Peltier, battery heat, conduction loss) → steady state of the
    /// network (lumped self-heating nodes: T_amb + P·R_th) → temperatures pushed back. The temperature update is
    /// under-relaxed (factor halved while the change grows) so that a positive feedback that has a stable
    /// fixed point (NTC heater, battery with falling resistance) converges, and a thermal runaway (no fixed point)
    /// is reported instead of returning an arbitrary state.
    ///
    /// Controllers (control blocks) are sampled once at t = 0 before the iteration: a block samples only when its
    /// sample time is due, and no time passes here, so integral action is not iterated (proportional action only).
    fn static_fields(&mut self) -> Result<(), String> {
        const MAX_IT: usize = 100;
        const TOL_T: f64 = 1e-6;
        const TOL_V: f64 = 1e-8;
        if let Some(rt) = self.circuit.as_mut() {
            // static equilibrium: the coupled rotors stand still (no back-EMF), the DC torque acts on the shafts
            for l in &rt.links {
                if let Some(m) = mech_of(&mut rt.circuit.elems[l.elem].kind) {
                    m.omega = 0.0;
                    m.ext_w0 = 0.0;
                    m.ext_acc = 0.0;
                }
            }
        }
        crate::control::sample(self, 0.0)?;
        let coupled = self.circuit.as_ref().is_some_and(|rt| {
            self.thermal.is_some()
                || self.refrig.is_some()
                || self.hyd.is_some()
                || rt.circuit.elems.iter().any(|e| {
                    eng::heat_of(&e.kind).is_some()
                        || matches!(
                            &e.kind,
                            Kind::Sw(s) if s.spec.kind != SwitchKind::Ideal && !s.ext_case && (s.spec.thermal.r_jc > 0.0 || s.spec.thermal.r_ca > 0.0)
                        )
                })
        });
        if self.circuit.is_none() || !coupled {
            if let Some(rt) = self.circuit.as_mut() {
                rt.circuit.dc_op()?;
            }
            // the liquid lines iterate with the thermal network themselves (hydraulics, then wall temperatures)
            let mut thermal_done = false;
            if let Some(h) = self.hyd.as_mut() {
                h.steady(&mut self.sim, self.thermal.as_mut())?;
                thermal_done = true;
            }
            if let Some(r) = self.refrig.as_mut() {
                r.steady(&mut self.sim, self.thermal.as_mut())?;
            } else if let (false, Some(th)) = (thermal_done, self.thermal.as_mut()) {
                th.steady()?;
            }
            return Ok(());
        }
        let mut relax = 1.0f64;
        let mut last_dt = f64::INFINITY;
        let mut x_prev: Vec<f64> = vec![];
        let mut converged = false;
        let mut worst = 0.0;
        // thermostats that flip at every iteration (no fixed point) are held; the iteration counts their switchings
        // (a contact counts operations once the run is live), which a static study does not report
        let mut guard = crate::thermal_net::HystGuard::default();
        let mut was_held = false;
        let mut live_before: Vec<(usize, bool)> = vec![];
        if let Some(rt) = self.circuit.as_mut() {
            for (i, e) in rt.circuit.elems.iter_mut().enumerate() {
                if let Some(y) = eng::heat_mut(&mut e.kind).and_then(|h| h.hyst.as_mut()) {
                    live_before.push((i, y.live));
                    y.live = true;
                }
            }
        }
        for _ in 0..MAX_IT {
            let Some(rt) = self.circuit.as_mut() else { break };
            let before: Vec<Option<[f64; 2]>> = rt.circuit.elems.iter().map(|e| temps_of(&e.kind)).collect();
            rt.circuit.dc_op()?;
            let dv = if x_prev.len() == rt.circuit.x.len() {
                let scale = 1.0 + rt.circuit.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                rt.circuit
                    .x
                    .iter()
                    .zip(&x_prev)
                    .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
                    / scale
            } else {
                f64::INFINITY
            };
            x_prev = rt.circuit.x.clone();
            static_self_heat(&mut rt.circuit);
            if let Some(th) = self.thermal.as_mut() {
                // heat of the operating point into the network, steady temperatures back into the elements; with
                // refrigerant loops the loops are solved with the network in between
                th.steady_coupled(&mut rt.circuit, &eng::dc_heat)?;
                if let Some(r) = self.refrig.as_mut() {
                    r.steady(&mut self.sim, Some(&mut *th))?;
                    th.steady_coupled(&mut rt.circuit, &eng::dc_heat)?;
                }
                if let Some(h) = self.hyd.as_mut() {
                    h.steady(&mut self.sim, Some(&mut *th))?;
                    th.steady_coupled(&mut rt.circuit, &eng::dc_heat)?;
                }
            } else if let Some(r) = self.refrig.as_mut() {
                r.steady(&mut self.sim, None)?;
            } else if let Some(h) = self.hyd.as_mut() {
                h.steady(&mut self.sim, None)?;
            }
            // steady junction temperatures for switches wired to a thermal network (r_jc > 0):
            // t_case was just updated by steady_coupled, now update tj = t_case + p_cond * r_jc
            // and refresh temperature-dependent device parameters before convergence check / next dc_op
            let t_amb = rt.circuit.opts.t_amb;
            for e in rt.circuit.elems.iter_mut() {
                if let Kind::Sw(s) = &mut e.kind
                    && s.ext_case
                {
                    s.update_static_tj(t_amb);
                }
            }
            // change of the temperatures and under-relaxed update
            let mut d_t = 0.0f64;
            let after: Vec<Option<[f64; 2]>> = rt.circuit.elems.iter().map(|e| temps_of(&e.kind)).collect();
            for (e, (b, a)) in rt.circuit.elems.iter_mut().zip(before.iter().zip(&after)) {
                if let (Some(b), Some(a)) = (b, a) {
                    d_t = d_t.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
                    if relax < 1.0 {
                        set_temps(&mut e.kind, [b[0] + relax * (a[0] - b[0]), b[1] + relax * (a[1] - b[1])]);
                    }
                }
            }
            worst = d_t;
            // `observe` stays true once the contacts are held: only the iteration that froze them is skipped (its
            // change included a switching), convergence is judged on the following ones
            let held = guard.observe(&mut rt.circuit);
            if held && !was_held {
                was_held = true;
                last_dt = f64::INFINITY;
                continue;
            }
            if d_t < TOL_T && dv < TOL_V {
                converged = true;
                break;
            }
            if d_t > last_dt {
                relax = (0.5 * relax).max(0.05);
            }
            last_dt = d_t;
        }
        if let Some(rt) = self.circuit.as_mut() {
            if let Some(m) = guard.finish(&mut rt.circuit) {
                self.log.push(m);
            }
            // the counting flag goes back to what it was (a run that follows must not count the start-up state)
            for (i, live) in live_before {
                if let Some(y) = eng::heat_mut(&mut rt.circuit.elems[i].kind).and_then(|h| h.hyst.as_mut()) {
                    y.ops = 0;
                    y.live = live;
                }
            }
            // Reset peak-temperature latches to the final steady-state temperatures so Static metrics
            // do not report intermediate Picard-iteration overshoots.
            for e in rt.circuit.elems.iter_mut() {
                if let Kind::Sw(s) = &mut e.kind {
                    s.tj_max = s.tj;
                } else if let Kind::Mosfet(m) = &mut e.kind {
                    m.tj_max = m.tj;
                } else if let Kind::Bjt(q) = &mut e.kind {
                    q.tj_max = q.tj;
                } else if let Kind::Shockley(d) = &mut e.kind {
                    d.tj_max = d.tj;
                } else if let Some(h) = eng::heat_mut(&mut e.kind) {
                    h.t_max = h.t;
                }
            }
            // refresh output channels from the converged static state (temperatures, resistances, powers)
            rt.circuit.collect();
        }
        if !converged {
            self.log.push(format!(
                "static electro-thermal iteration: no convergence in {MAX_IT} iterations (last temperature change {worst:.3e} K, relaxation {relax:.2}): a thermal runaway (the heat grows faster with the temperature than the cooling) has no steady state; the operating point shown is the last iterate"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_rate_schedule_substep_superstep_equal_and_flush() {
        // 1. Substepping (phys_dt < dt): dt = 0.01, phys_dt = 0.003 -> ceil(0.01/0.003) = 4 substeps of 0.0025.
        let mut acc = 0.0;
        let s_sub = MultiRateSchedule::plan(1.0, 0.01, 0.003, &mut acc);
        assert_eq!(acc, 0.0);
        match s_sub {
            MultiRateSchedule::Run {
                t_start,
                dt_sub,
                n,
                is_coarse,
            } => {
                assert_eq!(n, 4);
                assert!(!is_coarse);
                assert!((t_start - 1.0).abs() < 1e-15);
                assert!((dt_sub - 0.0025).abs() < 1e-15);
            }
            MultiRateSchedule::Skip => panic!("substep must not skip"),
        }
        let mut ts = Vec::new();
        let ran = s_sub
            .for_each::<()>(|k, n, t_sub, dt_sub, is_coarse| {
                ts.push((k, n, t_sub, dt_sub, is_coarse));
                Ok(())
            })
            .unwrap();
        assert!(ran);
        assert_eq!(ts.len(), 4);
        assert!((ts[3].2 - 1.0075).abs() < 1e-15);
        assert!((s_sub.total_dt() - 0.01).abs() < 1e-15);

        // 2. Superstepping (phys_dt > dt): dt = 0.01, phys_dt = 0.03 -> 2 skips, fires on step 3 with flushed acc = 0.03.
        let mut acc = 0.0;
        assert!(!MultiRateSchedule::will_run(0.01, 0.03, acc));
        assert_eq!(MultiRateSchedule::plan(0.00, 0.01, 0.03, &mut acc), MultiRateSchedule::Skip);
        assert!((acc - 0.01).abs() < 1e-15);
        assert!(!MultiRateSchedule::will_run(0.01, 0.03, acc));
        assert_eq!(MultiRateSchedule::plan(0.01, 0.01, 0.03, &mut acc), MultiRateSchedule::Skip);
        assert!((acc - 0.02).abs() < 1e-15);
        assert!(MultiRateSchedule::will_run(0.01, 0.03, acc));
        let s_sup = MultiRateSchedule::plan(0.02, 0.01, 0.03, &mut acc);
        assert_eq!(acc, 0.0, "accumulator must flush to 0 after firing");
        match s_sup {
            MultiRateSchedule::Run {
                t_start,
                dt_sub,
                n,
                is_coarse,
            } => {
                assert_eq!(n, 1);
                assert!(is_coarse);
                assert!((t_start - 0.0).abs() < 1e-12);
                assert!((dt_sub - 0.03).abs() < 1e-15);
            }
            MultiRateSchedule::Skip => panic!("superstep must fire on step 3"),
        }

        // 3. Equal rate (phys_dt == 0 or phys_dt == dt): single step, accumulator untouched.
        let mut acc = 0.0;
        let s_eq = MultiRateSchedule::plan(0.5, 0.01, 0.01, &mut acc);
        assert_eq!(
            s_eq,
            MultiRateSchedule::Run {
                t_start: 0.5,
                dt_sub: 0.01,
                n: 1,
                is_coarse: false,
            }
        );
        let s_zero = MultiRateSchedule::plan(0.5, 0.01, 0.0, &mut acc);
        assert_eq!(s_zero, s_eq);
    }

    #[test]
    fn multi_rate_schedule_start_immediate_and_coarse_only() {
        // Immediate start (CFD): fires on step 0 with dt = 0.01, then skips 2, fires on step 3 with dt = 0.03.
        let mut acc = 0.0;
        let mut started = false;
        let s0 = MultiRateSchedule::plan_start_immediate(0.0, 0.01, 0.03, &mut acc, &mut started);
        assert!(started);
        assert_eq!(acc, 0.0);
        assert_eq!(
            s0,
            MultiRateSchedule::Run {
                t_start: 0.0,
                dt_sub: 0.01,
                n: 1,
                is_coarse: true,
            }
        );
        assert_eq!(
            MultiRateSchedule::plan_start_immediate(0.01, 0.01, 0.03, &mut acc, &mut started),
            MultiRateSchedule::Skip
        );
        assert_eq!(
            MultiRateSchedule::plan_start_immediate(0.02, 0.01, 0.03, &mut acc, &mut started),
            MultiRateSchedule::Skip
        );
        let s3 = MultiRateSchedule::plan_start_immediate(0.03, 0.01, 0.03, &mut acc, &mut started);
        assert_eq!(acc, 0.0);
        match s3 {
            MultiRateSchedule::Run {
                t_start,
                dt_sub,
                n,
                is_coarse,
            } => {
                assert_eq!(n, 1);
                assert!(is_coarse);
                assert!((t_start - 0.01).abs() < 1e-12);
                assert!((dt_sub - 0.03).abs() < 1e-15);
            }
            MultiRateSchedule::Skip => panic!("step 3 must fire"),
        }

        // Coarse-only (control): fires immediately, then every phys_dt.
        let mut c_acc = 0.0;
        let mut c_started = false;
        assert!(MultiRateSchedule::plan_coarse_only(0.01, 0.03, &mut c_acc, &mut c_started));
        assert!(!MultiRateSchedule::plan_coarse_only(0.01, 0.03, &mut c_acc, &mut c_started));
        assert!(!MultiRateSchedule::plan_coarse_only(0.01, 0.03, &mut c_acc, &mut c_started));
        assert!(MultiRateSchedule::plan_coarse_only(0.01, 0.03, &mut c_acc, &mut c_started));
        assert_eq!(c_acc, 0.0);
    }

    #[test]
    fn wave_b_parallel_lumped_thermal_is_bit_identical_to_sequential() {
        use crate::model::{FnSpec, Project, StudyKind, Value};

        // Build a minimal multiphysics model: Chrono rigid body + lumped thermal mass + fixed temp + conduction.
        // Thermal has surfs.is_empty(), ext.is_empty(), attach.is_empty(), and pure == false (body present),
        // exercising Wave B (lumped thermal || Chrono mechanics) when thread_budget() >= 2.
        let mut p = Project::default();
        p.name = "WaveBBitExact".into();
        p.study.kind = StudyKind::Transient;
        p.study.dt = 1e-2;
        p.study.t_end = 0.05;
        p.study.threads = 1;

        let body = p.add("body", [0.0, 0.0]);
        p.set(body, "mass", Value::Num(2.0));

        let mass = p.add("th_mass", [200.0, 0.0]);
        p.set(mass, "c", Value::Num(50.0));
        p.set(mass, "T0", Value::Num(350.0));

        let cond = p.add("th_conduction", [350.0, 0.0]);
        p.set(cond, "r", Value::Num(0.5));

        let amb = p.add("th_temperature", [500.0, 0.0]);
        p.set(amb, "T", Value::Func(FnSpec::Const { v: 300.0 }));

        assert!(p.connect((mass, "node"), (cond, "a")));
        assert!(p.connect((cond, "b"), (amb, "node")));

        let (seq_y, seq_stats) = crate::run::with_thread_budget(Some(1), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open seq");
            cs.step_n(5).expect("step seq");
            (cs.sample(), cs.wave_stats())
        });
        let (par_y, par_stats) = crate::run::with_thread_budget(Some(2), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open par");
            cs.step_n(5).expect("step par");
            (cs.sample(), cs.wave_stats())
        });

        assert_eq!(seq_stats.wave_b_overlaps, 0);
        assert_eq!(par_stats.wave_b_overlaps, 5);
        assert_eq!(seq_y.len(), par_y.len());
        for (i, (&a, &b)) in seq_y.iter().zip(&par_y).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "channel {i} diverged between sequential ({a}) and Wave B parallel ({b})"
            );
        }
    }

    #[test]
    fn wave_a_parallel_circuit_and_hyd_is_bit_identical_to_sequential() {
        use crate::model::{FnSpec, Project, StudyKind, Value};

        // Build a minimal multi-domain model with an RC circuit + hydraulic cylinder circuit.
        // Circuit and hydraulics are disjoint Wave-A pre-Chrono domains, exercising Wave A overlap
        // (`circuit.advance || hyd_step_publish`) when thread_budget() >= 2.
        let mut p = Project::default();
        p.name = "WaveABitExact".into();
        p.study.kind = StudyKind::Transient;
        p.study.dt = 1e-3;
        p.study.t_end = 0.005;
        p.study.threads = 1;

        let vsrc = p.add("el_vsource", [0.0, 0.0]);
        p.set(vsrc, "dc", Value::Num(12.0));
        let res = p.add("el_resistor", [150.0, 0.0]);
        p.set(res, "r", Value::Num(100.0));
        let cap = p.add("el_capacitor", [300.0, 0.0]);
        p.set(cap, "c", Value::Num(1e-4));
        let gnd = p.add("el_ground", [150.0, 150.0]);
        assert!(p.connect((vsrc, "p"), (res, "p")));
        assert!(p.connect((res, "n"), (cap, "p")));
        assert!(p.connect((cap, "n"), (gnd, "p")));
        assert!(p.connect((vsrc, "n"), (gnd, "p")));

        let pump = p.add("hyd_ambient", [0.0, 300.0]);
        p.set(pump, "mode", Value::Choice("Flow source".into()));
        p.set(pump, "q", Value::Func(FnSpec::Const { v: 10.0 }));
        p.set(pump, "T", Value::Func(FnSpec::Const { v: 300.0 }));
        let ja = p.add("hyd_junction", [150.0, 300.0]);
        let cyl = p.add("hyd_cylinder", [300.0, 300.0]);
        let jb = p.add("hyd_junction", [450.0, 300.0]);
        let tank = p.add("hyd_tank", [600.0, 300.0]);
        assert!(p.connect((pump, "node"), (ja, "node")));
        assert!(p.connect((ja, "node"), (cyl, "a")));
        assert!(p.connect((cyl, "b"), (jb, "node")));
        assert!(p.connect((jb, "node"), (tank, "node")));

        let (seq_y, seq_stats) = crate::run::with_thread_budget(Some(1), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open seq");
            cs.step_n(5).expect("step seq");
            (cs.sample(), cs.wave_stats())
        });
        let (par_y, par_stats) = crate::run::with_thread_budget(Some(2), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open par");
            cs.step_n(5).expect("step par");
            (cs.sample(), cs.wave_stats())
        });

        assert_eq!(seq_stats.wave_a_overlaps, 0);
        assert_eq!(par_stats.wave_a_overlaps, 5);
        assert_eq!(seq_y.len(), par_y.len());
        for (i, (&a, &b)) in seq_y.iter().zip(&par_y).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "channel {i} diverged between sequential ({a}) and Wave A parallel ({b})"
            );
        }
    }
}

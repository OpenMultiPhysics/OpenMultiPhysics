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

use crate::assemble::{self, Built, MultiRateState};
use crate::cfd::link::CfdRt;
use crate::circuit::devices::SwitchKind;
use crate::circuit::engine::{self as eng, Circuit, Kind};
use crate::circuit::link::{
    InterfaceHistory, MotorLink, Runtime as CircuitRt, mech_of, push_electrodes, set_temps, static_self_heat,
    sync_machine, temps_of,
};
use crate::circuit::piezo;
use crate::control::CtlRt;
use crate::domain_runtime::{DEFAULT_COSIM_SCHEDULE, DomainId};
use crate::gas::link::GasRt;
use crate::hyd::link::HydRt;
use crate::mag::link::MagRuntime;
use crate::model::{Project, StudyKind, Value};
use crate::mpm::link::{MpmPendingStep, MpmRt};
use crate::realtime::{ControlTarget, LiveControl};
use crate::refrig::link::RefRt;
use crate::sph::link::SphRt;
use crate::thermal_net::Runtime as ThermalRt;
use crate::valvetrain::link::VtRt;
use crate::vbd::link::{VbdPendingStep, VbdRt};

/// Diagnostics summarizing which parallel Wave A / Wave B overlaps executed in the co-simulation stepper.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveStats {
    /// Macro steps where Wave A overlapped pure-Rust pre-Chrono domain solves (`circuit`, `sph`,
    /// and/or `gas` concurrently with peer Wave-A domains) via the persistent bounded Rayon wave pool.
    pub wave_a_overlaps: u64,
    /// Macro steps where Wave B overlapped lumped `thermal` (and/or RT-gated Jacobi `circuit`)
    /// stepping concurrently with Chrono mechanics (`chrono_step_with`) via the persistent bounded
    /// Rayon wave pool.
    pub wave_b_overlaps: u64,
    /// Macro steps where strictly RT-gated Jacobi staggered `Circuit || Chrono` executed in Wave B.
    pub wave_b_jacobi_circuit: u64,
}

/// Per-instance multi-rate accumulator table for `MpmRt` keyed by a weak reference to `mpm.buf`,
/// avoiding edits to `MultiRateState` / `MpmRt` while preventing memory leaks and pointer-reuse ABA.
fn mpm_mr_table() -> &'static std::sync::Mutex<Vec<(std::sync::Weak<std::sync::Mutex<Vec<f64>>>, f64)>> {
    static TBL: std::sync::OnceLock<std::sync::Mutex<Vec<(std::sync::Weak<std::sync::Mutex<Vec<f64>>>, f64)>>> =
        std::sync::OnceLock::new();
    TBL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

fn mpm_mr_plan(mpm: &crate::mpm::link::MpmRt, t0: f64, dt: f64, mpm_dt: f64) -> MultiRateSchedule {
    if !MultiRateSchedule::is_superstep(dt, mpm_dt) {
        let mut dummy = 0.0;
        return MultiRateSchedule::plan(t0, dt, mpm_dt, &mut dummy);
    }
    let key = std::sync::Arc::downgrade(&mpm.buf);
    let mut guard = mpm_mr_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(w, _)| w.strong_count() > 0);
    if let Some((_, acc)) = guard.iter_mut().find(|(w, _)| w.ptr_eq(&key)) {
        MultiRateSchedule::plan(t0, dt, mpm_dt, acc)
    } else {
        let mut acc = 0.0;
        let sched = MultiRateSchedule::plan(t0, dt, mpm_dt, &mut acc);
        guard.push((key, acc));
        sched
    }
}

fn mpm_mr_reset(mpm: &crate::mpm::link::MpmRt) {
    let key = std::sync::Arc::downgrade(&mpm.buf);
    let mut guard = mpm_mr_table().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|(w, _)| w.strong_count() > 0 && !w.ptr_eq(&key));
}

/// Cached persistent Rayon thread pools keyed by thread count (`2..=cores`) for Wave A / Wave B
/// co-simulation overlap, eliminating per-step OS `pthread_create` overhead while honoring
/// [`crate::run::thread_budget`].
fn wave_rayon_pool(n_threads: usize) -> Option<std::sync::Arc<rayon::ThreadPool>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    let n = n_threads.max(2);
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(p) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&n).cloned() {
        return Some(p);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .stack_size(8 << 20)
        .thread_name(move |i| format!("omp-wave-{n}-{i}"))
        .build()
        .ok()
        .map(Arc::new)?;
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    Some(guard.entry(n).or_insert(pool).clone())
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
    Run { t_start: f64, dt_sub: f64, n: usize, is_coarse: bool },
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
            Self::Run { t_start: t0, dt_sub: dt / n as f64, n, is_coarse: false }
        } else if Self::is_superstep(dt, phys_dt) {
            *acc += dt;
            if *acc >= phys_dt - 1e-12 {
                let dt_d = *acc;
                *acc = 0.0;
                Self::Run { t_start: t0 + dt - dt_d, dt_sub: dt_d, n: 1, is_coarse: true }
            } else {
                Self::Skip
            }
        } else {
            Self::Run { t_start: t0, dt_sub: dt, n: 1, is_coarse: false }
        }
    }

    /// Like [`MultiRateSchedule::plan`], but when superstepping fires immediately on the first macro step
    /// (`!*started`), flushing `acc` (used by CFD).
    pub fn plan_start_immediate(t0: f64, dt: f64, phys_dt: f64, acc: &mut f64, started: &mut bool) -> Self {
        if Self::is_substep(dt, phys_dt) {
            let n = Self::sub_count(dt, phys_dt);
            Self::Run { t_start: t0, dt_sub: dt / n as f64, n, is_coarse: false }
        } else if Self::is_superstep(dt, phys_dt) {
            *acc += dt;
            if !*started || *acc >= phys_dt - 1e-12 {
                let dt_d = *acc;
                *started = true;
                *acc = 0.0;
                Self::Run { t_start: t0 + dt - dt_d, dt_sub: dt_d, n: 1, is_coarse: true }
            } else {
                Self::Skip
            }
        } else {
            Self::Run { t_start: t0, dt_sub: dt, n: 1, is_coarse: false }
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
    pub fn for_each<E>(&self, mut f: impl FnMut(usize, usize, f64, f64, bool) -> Result<(), E>) -> Result<bool, E> {
        match *self {
            Self::Skip => Ok(false),
            Self::Run { t_start, dt_sub, n, is_coarse } => {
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
            return Err(format!(
                "stepped simulation needs a Transient study (the study is '{}')",
                proj.study.kind.name()
            ));
        }
        if let Some(t) = threads {
            let cap = t.max(1);
            proj.study.threads = if proj.study.threads == 0 { cap } else { proj.study.threads.min(cap) };
        }
        let (mut b, dt) = Self::build(&proj, case)?;
        b.capture_initial_state();
        let controls: Vec<&LiveControl> = b.live_controls.iter().collect();
        let in_names = unique(controls.iter().map(|c| format!("{} | {}", c.comp_name, c.label)).collect());
        let inputs: Vec<CoSimInput> = controls
            .iter()
            .zip(in_names)
            .map(|(c, name)| CoSimInput {
                name,
                comp: c.comp_name.clone(),
                label: c.label.clone(),
                unit: c.unit.clone(),
                min: c.min,
                max: c.max,
                initial: c.initial,
            })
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
            params_dirty: false,
            wave_stats: WaveStats::default(),
        })
    }

    /// Assembly, study settings, initialization and the controller sample at t = 0 (as the real-time worker does).
    fn build(proj: &Project, case: usize) -> Result<(Built, f64), String> {
        let issues = crate::validate::validate(proj);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(proj)).collect();
        if !errors.is_empty() {
            return Err(format!("the model is not valid:\n  - {}", errors.join("\n  - ")));
        }
        let mut b = assemble::assemble_interactive(proj, case)?;
        if let Some(s) = b.sensors_mut() {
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
        self.b.initial_state.is_some() && !self.params_dirty
    }

    /// Restores the simulation to `t = 0` in-place from the captured initial snapshot when possible,
    /// avoiding Chrono system teardown and re-assembly.
    ///
    /// Returns `Ok(true)` if the fast in-place restore was used, or `Ok(false)` if the call fell back
    /// to [`CoSim::reset_full`] (e.g. unsupported co-simulated domain, active contacts at reset time,
    /// Chrono checkpoint rejection, or parameters modified via [`CoSim::set_case_param`] / [`CoSim::set_param`]).
    pub fn reset_in_place(&mut self) -> Result<bool, String> {
        if !self.params_dirty && self.b.reset_in_place()? {
            self.u = self.inputs.iter().map(|i| i.initial).collect();
            self.touched.fill(false);
            self.applied.fill(None);
            self.steps = 0;
            self.wave_stats = WaveStats::default();
            return Ok(true);
        }
        self.reset_full()?;
        Ok(false)
    }

    /// Destroys and re-assembles the model from `self.project`, resetting to `t = 0` and capturing a fresh
    /// initial state snapshot for subsequent [`CoSim::reset_in_place`] calls.
    pub fn reset_full(&mut self) -> Result<(), String> {
        let (mut b, dt) = Self::build(&self.project, self.case)?;
        b.capture_initial_state();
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
        self.b.initial_gravity = g;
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
        self.b.sim.time() + self.b.mr.mech_acc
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
        self.inputs
            .iter()
            .position(|i| i.name == t)
            .or_else(|| self.inputs.iter().position(|i| i.name.eq_ignore_ascii_case(t)))
    }
    pub fn output_index(&self, name: &str) -> Option<usize> {
        let t = name.trim();
        self.outputs
            .iter()
            .position(|o| o.name == t)
            .or_else(|| self.outputs.iter().position(|o| o.name.eq_ignore_ascii_case(t)))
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
            self.b.mark_live_input_dirty(4);
            self.applied[i] = Some(v);
        }
    }

    /// Advances the model by one study step `dt` with the held inputs.
    pub fn step(&mut self) -> Result<(), String> {
        self.step_ex(true)
    }

    /// Advances one study step `dt` with the held inputs, optionally deferring pure-Rust channel
    /// output formatting (`circuit`, `thermal`, `gas`) when `need_outputs` is `false`.
    ///
    /// Step-level probe readers (such as `control` / PLC blocks) automatically force output refresh
    /// inside [`Built::step_inner`], preserving bit-identical closed-loop control.
    fn step_ex(&mut self, need_outputs: bool) -> Result<(), String> {
        self.apply_inputs();
        self.b.step_with_stats_ex(self.dt, &mut self.wave_stats, need_outputs)?;
        self.steps += 1;
        Ok(())
    }

    /// Parallel Wave A / Wave B overlap diagnostics recorded since assembly or reset.
    pub fn wave_stats(&self) -> WaveStats {
        self.wave_stats
    }

    /// Advances the model by `n` (at least 1) study steps `dt` with the held inputs.
    ///
    /// Intermediate sub-repeats (`i + 1 < count`) defer pure-Rust output formatting unless an
    /// active step-level probe reader (e.g. a controller) requires per-step outputs.
    pub fn step_n(&mut self, n: usize) -> Result<(), String> {
        let count = n.max(1);
        for i in 0..count {
            self.step_ex(i + 1 == count)?;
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
        let count = n as usize;
        self.step_n(count)?;
        Ok(count)
    }

    /// All result channels at the current time, in the order of [`CoSim::outputs`].
    pub fn sample(&mut self) -> Vec<f64> {
        self.b.flush_deferred_outputs();
        crate::run::record_sample(&mut self.b)
    }

    /// Evaluates only the result channels listed in `out_indices` into `dst` without cloning pure-Rust
    /// domain output vectors or evaluating unselected channels.
    pub fn sample_selected_into(&mut self, out_indices: &[usize], dst: &mut [f64]) -> Result<(), String> {
        if dst.len() != out_indices.len() {
            return Err(format!(
                "output buffer length {} does not match {} requested channel(s)",
                dst.len(),
                out_indices.len()
            ));
        }
        let n_ch = self.b.channels.len();
        for &k in out_indices {
            if k >= n_ch {
                return Err(format!("output index {k} out of range (model has {n_ch})"));
            }
        }
        self.b.flush_deferred_outputs();
        {
            let Built { sim, channels, domains, .. } = &mut self.b;
            let mut cache = domains.eval_cache(Default::default());
            for (slot, &k) in dst.iter_mut().zip(out_indices.iter()) {
                *slot = assemble::eval_probe(sim, &mut cache, &channels[k].probe);
            }
        }
        if let Some(c) = self.b.circuit_mut() {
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
        let Some(rt) = self.b.sensors() else {
            return Vec::new();
        };
        rt.raw_captures().iter().map(|r| (r.comp.clone(), r.kind.clone())).collect()
    }

    fn find_raw_capture(&self, comp: &str) -> Option<&crate::sensors::SensorRawCapture> {
        let rt = self.b.sensors()?;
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

/// Largest rung in the discrete adaptive step ladder in `[dt_fine, dt_coarse]` not exceeding `h`.
/// Uses fixed millisecond rungs when `dt_coarse <= 20 ms` and geometric `1.5^k * dt_fine` rungs
/// for larger macro-scale steps (e.g. quasi-static creep/thermal runs) so consecutive steps stay
/// quantized for Chrono Jacobian reuse without jumping 3x-5x directly to `dt_coarse`.
fn snap_ladder_floor(h: f64, dt_fine: f64, dt_coarse: f64) -> f64 {
    let dt_fine = dt_fine.min(dt_coarse);
    if !h.is_finite() || !dt_fine.is_finite() || !dt_coarse.is_finite() || dt_fine <= 0.0 {
        return dt_fine;
    }
    let h_lim = h.clamp(dt_fine, dt_coarse) * (1.0 + 1e-9);
    if dt_coarse <= *MECH_STEP_LADDER.last().unwrap() * (1.0 + 1e-9) {
        let mut best = dt_fine;
        for &r in &MECH_STEP_LADDER {
            if r > dt_fine * (1.0 + 1e-9) && r < dt_coarse * (1.0 - 1e-9) && r <= h_lim {
                best = r;
            }
        }
        if dt_coarse <= h_lim {
            best = dt_coarse;
        }
        return best;
    }
    if dt_coarse <= h_lim {
        return dt_coarse;
    }
    let mut best = dt_fine;
    let mut r = dt_fine * 1.5;
    while r < dt_coarse * (1.0 - 1e-9) && r <= h_lim {
        best = r;
        r *= 1.5;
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
    if dt_coarse <= *MECH_STEP_LADDER.last().unwrap() * (1.0 + 1e-9) {
        for &r in &MECH_STEP_LADDER {
            if r > cur * (1.0 + 1e-9) && r > dt_fine * (1.0 + 1e-9) && r < dt_coarse * (1.0 - 1e-9) {
                return r;
            }
        }
        return dt_coarse;
    }
    target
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
        let mut s = link_state_sim(sim, l);
        // For inductive DC machines with implicit electromagnetic damping (l.damp > 0), full linear
        // speed extrapolation introduces a phase lag between the instantaneous damper compensation
        // (+l.damp * w_bar) and the lagged armature current (tau_el = L_a / R_a), which can
        // destabilize the TR-BDF2 / Chrono exchange when tau_em << dt. Attenuating the extrapolated
        // slope by dt / (dt + tau_el) preserves unconditional stability for all (tau_el / dt, c*dt/J)
        // and reduces to full extrapolation as L_a -> 0.
        if l.damp > 0.0
            && let Kind::Dcm(m) = &rt.circuit.elems[l.elem].kind
            && m.la > 0.0
        {
            let tau_el = m.la / m.ra.max(1e-9);
            s[2] *= dt / (dt + tau_el);
        }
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
    rt.prepare_piezo_mech(sim, dt);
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
    rt.scatter_piezo_mech(sim, dt);
    push_electrodes(sim, rt);
    for ((l, wb), w0) in rt.links.iter().zip(w_bar).zip(w_start) {
        let f_rad_avg = match &rt.circuit.elems[l.elem].kind {
            Kind::Dcm(d) if d.linear && d.rad_m > 0.0 => d.f_rad_mean,
            _ => 0.0,
        };
        if let Some(m) = mech_of(&mut rt.circuit.elems[l.elem].kind) {
            let t_avg = m.t_int / dt;
            sim.shaft_torque_set(l.item, t_avg + l.damp * wb - f_rad_avg);
            let _ = track_power_bond;
            motor_bonds.push((l.clone(), w0, wb, t_avg));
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
    Ok { steps: u64, min_h: f64, max_h: f64, h_cur: f64 },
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
        self.step_ex(dt, true)
    }

    /// Like [`Built::step`], optionally deferring pure-Rust per-step channel collection
    /// (`circuit.collect()`, `thermal.outputs()`) when `need_outputs` is `false`.
    ///
    /// When any step-level probe reader (e.g. `control` / PLC blocks) is active, outputs are
    /// refreshed automatically so closed-loop feedback remains 100% bit-identical. Call
    /// [`Built::flush_deferred_outputs`] before sampling result channels after any step invoked
    /// with `need_outputs == false`.
    pub fn step_ex(&mut self, dt: f64, need_outputs: bool) -> Result<(), String> {
        self.step_inner(dt, false, |_, _| {}, None, need_outputs)
    }

    /// Flushes any deferred per-step output channel formatting (`circuit`, `thermal`, `gas`, `hyd`)
    /// before sampling [`Built::channels`].
    pub fn flush_deferred_outputs(&mut self) {
        self.domains.flush_all_outputs();
    }

    /// True when any active subsystem will read result channel buffers at the next macro step
    /// (`t_next`, advancing by `dt`), either via a non-control probe reader or a controller whose
    /// sampling cadence fires at `t_next`.
    #[inline]
    fn has_step_probe_readers_at(&self, dt: f64, t_next: f64) -> bool {
        if self.domains.iter().any(|(id, d)| id != DomainId::Control && d.has_step_probe_readers()) {
            return true;
        }
        self.control().is_some_and(|c| {
            MultiRateSchedule::will_run(dt, self.substeps.control_dt, self.mr.control_acc)
                && c.will_sample_at(t_next)
        })
    }

    /// Drains any dispatched MPM/VBD GPU helper replies without applying loads when a step aborts early.
    fn cancel_pending_gpu_helpers(
        &mut self,
        mpm_pending: Option<MpmPendingStep>,
        vbd_pending: Option<VbdPendingStep>,
    ) {
        if let Some(pending) = mpm_pending
            && let Some(mpm) = self.domains.get_mut_typed::<MpmRt>()
        {
            mpm.cancel_step(pending);
        }
        if let Some(pending) = vbd_pending
            && let Some(vbd) = self.domains.get_mut_typed::<VbdRt>()
        {
            vbd.cancel_pre_step(pending);
        }
    }

    /// Sets a real-time-only iteration cap for iterative Chrono VI solvers (BB, APGD, PSOR, ADMM).
    ///
    /// Invoked exclusively by interactive real-time mode; Regular / Opt / MC studies retain their
    /// full solver iteration limits.
    pub fn set_rt_vi_cap(&mut self, max_iters: usize) {
        let cap = max_iters.min(i32::MAX as usize) as i32;
        self.sim.set_vi_iteration_cap(cap);
    }

    /// Upgrades `self.substeps` to [`crate::model::PhysicsSteps::rt_fast_profile`] when the model
    /// uses default fixed stepping (`self.substeps.is_default()`), resets multi-rate accumulators,
    /// enables modified-Newton automatic Jacobian reuse where safe, and captures the `t = 0`
    /// in-place reset snapshot if eligible.
    pub fn apply_rt_fast_profile(&mut self) {
        if self.substeps.is_default() {
            let has_mech = !self.sim.is_pure_clock() && !self.sim.is_inert() && !self.domains.has_sim_step_owner();
            let has_cfd = self.domains.has(DomainId::Cfd);
            let has_thermal = self.domains.has(DomainId::Thermal);
            let has_gas = self.domains.has(DomainId::Gas) || self.domains.has(DomainId::Valvetrain);
            let has_circuit = self.domains.has(DomainId::Circuit);
            let dt = if self.study_dt > 0.0 && self.study_dt.is_finite() { self.study_dt } else { self.mr.last_dt };
            self.substeps =
                crate::model::PhysicsSteps::rt_fast_profile(dt, has_mech, has_cfd, has_thermal, has_gas, has_circuit)
                    .with_rt_particle_cadences(
                        dt,
                        self.domains.has(DomainId::Sph),
                        self.domains.has(DomainId::Mpm),
                        has_gas || has_circuit,
                    );
            self.mr.mech_acc = 0.0;
            self.mr.cfd_acc = 0.0;
            self.mr.thermal_acc = 0.0;
            self.mr.gas_acc = 0.0;
            self.mr.hyd_acc = 0.0;
            self.mr.refrig_acc = 0.0;
            self.mr.mag_acc = 0.0;
            self.mr.control_acc = 0.0;
            self.mr.mech_dt_cur = 0.0;
            self.mr.thermal_dt_cur = 0.0;
            if let Some(sph) = self.sph_mut() {
                sph.mr_acc = 0.0;
            }
            if let Some(mpm) = self.mpm() {
                mpm_mr_reset(mpm);
            }
            if has_mech {
                self.sim.set_auto_jacobian(true);
            }
        }
        if let Some(cfd) = self.cfd_mut() {
            cfd.set_rt_fast_mode(true);
        }
        if !self.initial_checkpoint_attempted && self.sim.time() == 0.0 && self.mr.mech_steps_taken == 0 {
            self.capture_initial_state();
        }
    }

    /// Marks live controls / vehicle inputs active for at least `steps` mechanics steps so
    /// FEA/contact hibernation stays disengaged during user interaction.
    #[inline]
    pub fn mark_live_input_dirty(&mut self, steps: u32) {
        self.mr.live_input_dirty_steps = self.mr.live_input_dirty_steps.max(steps);
    }

    /// Returns `true` when every active domain on `self` can be restored cleanly in-place without
    /// full re-assembly.
    pub(crate) fn domains_support_in_place_reset(&self) -> bool {
        self.domains.all_support_in_place_reset()
            && self.vehicle_viz.is_empty()
            && self.clouds.is_empty()
            && self.terrains.is_empty()
            && self.live_vehicles.is_empty()
    }

    /// Captures the `t = 0` initial state of Chrono (`Sim::state_save`) and eligible pure-Rust
    /// domains for subsequent [`Built::reset_in_place`] calls.
    pub(crate) fn capture_initial_state(&mut self) -> bool {
        self.initial_checkpoint_attempted = true;
        if !self.domains_support_in_place_reset() {
            self.initial_state = None;
            return false;
        }
        if self.sim.state_save().is_err() {
            self.initial_state = None;
            return false;
        }
        self.initial_state = Some(crate::assemble::BuiltInitialState {
            domain_states: self.domains.capture_reset_states(),
            mr: self.mr.clone(),
        });
        true
    }

    /// Restores the simulation to `t = 0` in-place from the captured initial snapshot when every
    /// active domain supports in-place reset and no contacts are active at reset time.
    ///
    /// Returns `Ok(true)` if the fast in-place restore succeeded, or `Ok(false)` cleanly when any
    /// active domain lacks in-place reset support, contacts are active, no snapshot exists, or
    /// Chrono rejects checkpoint restore (allowing callers to fall back to full re-assembly).
    pub fn reset_in_place(&mut self) -> Result<bool, String> {
        if !self.domains_support_in_place_reset() || self.initial_state.is_none() {
            return Ok(false);
        }
        // Active contacts may hold tangential friction history in Chrono's contact container;
        // fall back to full rebuild when contacts are active at the reset instant.
        if self.sim.activity_probe().n_contacts != 0 {
            return Ok(false);
        }
        // Disable live-control overrides BEFORE state_restore() so Chrono's internal Update()
        // evaluates original t = 0 functions rather than stale overrides.
        let targets: Vec<ControlTarget> = self.live_controls.iter().map(|c| c.target.clone()).collect();
        for target in &targets {
            crate::realtime::apply_live_control(self, target, false, 0.0, 0.0);
        }
        if self.sim.state_restore().is_err() {
            return Ok(false);
        }
        self.sim.set_gravity(self.initial_gravity);
        if let Some(snap) = &self.initial_state {
            let _ = self.domains.restore_reset_states(&snap.domain_states, &mut self.sim);
            self.mr = snap.mr.clone();
        }
        let _ = self.domains.reset_in_place_ordered(DEFAULT_COSIM_SCHEDULE.reset_in_place_order, &mut self.sim);
        self.sim.reset_step_timing();
        let _ = crate::control::sample(self, 0.0);
        self.flush_deferred_outputs();
        self.cosim_energy.reset();
        self.log.clear();
        Ok(true)
    }

    /// Evaluates result channels when `cfd` / `sph` are temporarily owned by an
    /// asynchronous real-time background worker (`omp-rt-slow`).
    pub(crate) fn record_sample_with_slow_overrides(
        &mut self,
        selected: Option<&[usize]>,
        cfd_override: &[f64],
        sph_override: &[f64],
        cfd_conv_override: Option<(f64, f64, f64)>,
    ) -> Vec<f64> {
        let n_ch = self.channels.len();
        if let Some(indices) = selected
            && indices.is_empty()
        {
            if let Some(c) = self.circuit_mut() {
                c.circuit.reset_holds();
            }
            return vec![0.0; n_ch];
        }
        let (circ_ips, circ_rej, circ_unconv) = if let Some(c) = self.domains.get_typed::<CircuitRt>() {
            let st = c.circuit.stats;
            let d_steps = st.steps.saturating_sub(self.mr.circ_prev_steps);
            let d_iters = st.iterations.saturating_sub(self.mr.circ_prev_iters);
            self.mr.circ_prev_steps = st.steps;
            self.mr.circ_prev_iters = st.iterations;
            let ips = if d_steps > 0 { d_iters as f64 / d_steps as f64 } else { 0.0 };
            (ips, st.rejected as f64, st.unconverged as f64)
        } else {
            (0.0, 0.0, 0.0)
        };
        let (cfd_ulat, cfd_iters, cfd_res) =
            self.cfd().map_or_else(|| cfd_conv_override.unwrap_or((0.0, 0.0, 0.0)), |c| c.convergence_stats());
        let conv = assemble::SolverConvSnap {
            newton_terminated: self.sim.newton_terminated() as f64,
            step_size: if self.mr.mech_dt_cur > 0.0 { self.mr.mech_dt_cur } else { self.mr.last_dt },
            power_bond_eps: self.mr.power_bond_last_eps,
            thermal_step_size: if self.mr.thermal_dt_cur > 0.0 { self.mr.thermal_dt_cur } else { self.mr.last_dt },
            circuit_iters_per_step: circ_ips,
            circuit_rejected_steps: circ_rej,
            circuit_unconverged_steps: circ_unconv,
            cfd_max_lattice_vel: cfd_ulat,
            cfd_coupling_iters: cfd_iters,
            cfd_coupling_residual: cfd_res,
        };
        let sample = {
            let Built { sim, channels, domains, .. } = self;
            let mut cache = domains.eval_cache_with_overrides(conv, cfd_override, sph_override);
            match selected {
                None => channels.iter().map(|ch| assemble::eval_probe(sim, &mut cache, &ch.probe)).collect(),
                Some(indices) => {
                    let mut out = vec![0.0; channels.len()];
                    for &idx in indices {
                        if let Some(ch) = channels.get(idx) {
                            out[idx] = assemble::eval_probe(sim, &mut cache, &ch.probe);
                        }
                    }
                    out
                }
            }
        };
        if let Some(c) = self.circuit_mut() {
            c.circuit.reset_holds();
        }
        sample
    }

    /// True when Chrono mechanics is superstepping (`mech_dt > dt`) cleanly without fixed-grid
    /// TDPF hydrodynamics or shaft-coupled electrical machines that sample Chrono every macro step.
    #[inline]
    fn mech_superstep_active(&self, dt: f64) -> bool {
        !self.sim.is_pure_clock()
            && !self.domains.has_sim_step_owner()
            && self.circuit().is_none_or(|c| c.links.is_empty() && c.piezo_mech.is_empty())
            && MultiRateSchedule::is_superstep(dt, self.substeps.mech_dt)
    }

    /// Probes live Chrono-function controls and live vehicles at `t_now`, bumping
    /// `self.mr.live_input_dirty_steps` whenever an input changes or applies a non-zero active load,
    /// and returns `true` while live input activity blocks FEA/contact hibernation.
    fn poll_live_input_activity(&mut self, t_now: f64) -> bool {
        let mut active_now = false;
        if !self.live_controls.is_empty() {
            let n_fn = self.live_controls.iter().filter(|c| matches!(c.target, ControlTarget::ChronoFn(_))).count();
            let had_prev = self.mr.live_fn_last.len() == n_fn;
            if !had_prev {
                self.mr.live_fn_last.resize(n_fn, 0.0);
            }
            let mut fn_idx = 0usize;
            for i in 0..self.live_controls.len() {
                if let ControlTarget::ChronoFn(fid) = self.live_controls[i].target {
                    let is_pos = self.live_controls[i].is_position;
                    let v = self.sim.function_eval(fid, t_now);
                    let prev = self.mr.live_fn_last[fn_idx];
                    let changed = !had_prev || (v - prev).abs() > 1e-12;
                    let non_zero_load =
                        if is_pos { self.sim.function_der(fid, t_now).abs() > 1e-9 } else { v.abs() > 1e-9 };
                    if changed || non_zero_load {
                        active_now = true;
                    }
                    self.mr.live_fn_last[fn_idx] = v;
                    fn_idx += 1;
                }
            }
        }
        for i in 0..self.live_vehicles.len() {
            let vid = self.live_vehicles[i].vehicle_id;
            let raw = self.sim.vehicle_get(vid);
            let speed = raw.get(6).copied().unwrap_or(0.0);
            let throttle = raw.get(13).copied().unwrap_or(0.0);
            let steering = raw.get(14).copied().unwrap_or(0.0);
            if throttle.abs() > 1e-4 || steering.abs() > 1e-4 || speed.abs() > 1e-3 {
                active_now = true;
                break;
            }
        }
        if active_now {
            self.mr.live_input_dirty_steps = self.mr.live_input_dirty_steps.max(4);
        }
        let blocked = self.mr.live_input_dirty_steps > 0;
        if self.mr.live_input_dirty_steps > 0 {
            self.mr.live_input_dirty_steps -= 1;
        }
        blocked
    }

    /// Like [`Built::step_ex`], recording Wave A / Wave B overlap counters in `stats`.
    pub(crate) fn step_with_stats_ex(
        &mut self,
        dt: f64,
        stats: &mut WaveStats,
        need_outputs: bool,
    ) -> Result<(), String> {
        self.step_inner(dt, false, |_, _| {}, Some(stats), need_outputs)
    }

    /// True if any active physics domain requires a strictly constant macro time step
    /// (hydraulic Method-of-Characteristics wave pipes or Chrono::FSI-TDPF wave hydrodynamics).
    pub fn has_fixed_grid_domain(&self) -> bool {
        self.domains.has_fixed_grid()
    }

    /// Signed temperature margin `T - T_thresh` [K] closest to zero across all `el_thermostat`
    /// elements in the circuit (switches when the margin crosses 0).
    pub fn thermostat_guard_margin(&self) -> Option<f64> {
        let rt = self.circuit()?;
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
        let rt = self.circuit()?;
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

    /// Completes a pipelined async CFD step against the current thermal network and bumps counters.
    fn finish_async_cfd(&mut self, t_cfd1: f64, dt_cfd: f64) -> Result<(), String> {
        let t_dom = std::time::Instant::now();
        if let Some(mut cfd) = self.domains.take_typed::<CfdRt>() {
            let r = cfd.finish_async_step_with_thermal(
                &mut self.sim,
                self.domains.get_mut_typed::<ThermalRt>(),
                t_cfd1,
                dt_cfd,
            );
            self.domains.put_typed(cfd);
            self.sim.domain_timers_mut().cfd += t_dom.elapsed().as_secs_f64();
            r?;
        }
        self.mr.async_cfd_steps += 1;
        Ok(())
    }

    /// Synchronizes post-thermal temperatures into magnetics, mechanical loss/fade elements,
    /// conducting electrostatic FE parts, decomposition vent gas flows, and circuit thermostats/outputs.
    fn post_thermal_sync(&mut self, dt_th: f64, eff_need_outputs: bool, step_event: &mut bool) -> Result<(), String> {
        if let Some(mut mag) = self.domains.take_typed::<MagRuntime>() {
            if let Some(th) = self.domains.get_typed::<ThermalRt>() {
                mag.pull_temp_from_thermal(th);
            }
            self.domains.put_typed(mag);
        }
        if !self.mech_heat.is_empty()
            && let Some(th) = self.domains.get_typed::<ThermalRt>()
        {
            crate::assemble::mech_heat_pull_temp(&mut self.mech_heat, th);
        }
        if !self.electro.is_empty() {
            let th_opt = self.domains.get_typed::<ThermalRt>();
            for ep in &self.electro {
                if ep.has_thermal_coupling() {
                    ep.pull_temperature(&mut self.sim, th_opt)?;
                }
            }
        }
        if self.domains.has(DomainId::Gas)
            && self.thermal().is_some_and(|th| th.has_reaction_vents())
            && let Some(mut th) = self.domains.take_typed::<ThermalRt>()
        {
            let vents = th.take_reaction_vents(dt_th);
            self.domains.put_typed(th);
            if !vents.is_empty()
                && let Some(gas) = self.domains.get_mut_typed::<GasRt>()
            {
                gas.set_reaction_vents(&vents);
            }
        }
        if self.circuit().is_some_and(|rt| rt.has_echem_thermal())
            && let Some(mut rt) = self.domains.take_typed::<CircuitRt>()
        {
            if let Some(th) = self.domains.get_typed::<ThermalRt>() {
                rt.pull_echem_temp(th);
            }
            self.domains.put_typed(rt);
        }
        if let Some(rt) = self.domains.get_mut_typed::<CircuitRt>() {
            let ops_now = thermostat_ops_total(&rt.circuit);
            if ops_now > rt.last_thermostat_ops {
                self.mr.events_localized += ops_now - rt.last_thermostat_ops;
                rt.last_thermostat_ops = ops_now;
                *step_event = true;
            }
            if eff_need_outputs {
                rt.circuit.collect();
            } else {
                rt.circuit.mark_outputs_dirty();
            }
        }
        Ok(())
    }

    /// Arms a one-step ZOH order-drop on all interface extrapolators after a discrete event
    /// or energy-residual excursion.
    fn arm_zoh_order_drop(&mut self) {
        if let Some(rt) = self.circuit_mut() {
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
        self.step_inner(dt, true, on_substep, None, true)
    }

    /// Sequential execution of the Wave-A pre-Chrono domains still resident on `self`
    /// (`circuit` if not overlapped or deferred to RT Jacobi Wave B, `mag`, `gas` if not overlapped,
    /// non-strong `cfd` if not launched async upfront, `sph` if not overlapped, `mpm` if not
    /// launched async upfront, `refrig` if not overlapped, `hyd` if not overlapped).
    #[allow(clippy::too_many_arguments)]
    fn step_wave_a_remaining(
        &mut self,
        t0: f64,
        dt: f64,
        skip_circuit: bool,
        gas_sched: MultiRateSchedule,
        cfd_needs_rem: bool,
        cfd_sched: MultiRateSchedule,
        sph_sched: MultiRateSchedule,
        mpm_sched: MultiRateSchedule,
        refrig_sched: MultiRateSchedule,
        hyd_sched: MultiRateSchedule,
        thermal_will_run: bool,
        track_power_bond: bool,
        need_outputs: bool,
        motor_bonds: &mut Vec<(MotorLink, f64, f64, f64)>,
        step_event: &mut bool,
    ) -> Result<(), String> {
        if !skip_circuit && let Some(mut rt) = self.domains.take_typed::<CircuitRt>() {
            let t_dom = std::time::Instant::now();
            let r = (|| -> Result<(), String> {
                let t0_c = rt.circuit.t;
                if let Some(mag) = self.domains.get_mut_typed::<MagRuntime>() {
                    mag.prepare_circuit_ports(t0_c, dt, &mut rt.circuit, &mut self.sim)?;
                }
                let (w_bar, w_start) = prepare_circuit_motors(&mut self.sim, &mut rt, dt, self.substeps.any_active());
                rt.step_ex(dt, need_outputs)?;
                if rt.has_echem_thermal()
                    && let Some(th) = self.domains.get_mut_typed::<ThermalRt>()
                {
                    rt.push_echem_heat(th);
                }
                if rt.has_live_fuel_cell_gas() {
                    let fc_flows = rt.take_echem_fc_gas_flows();
                    if let Some(gas) = self.domains.get_mut_typed::<GasRt>() {
                        gas.set_fuel_cell_flows(&fc_flows);
                    }
                }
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
                Ok(())
            })();
            self.domains.put_typed(rt);
            self.sim.domain_timers_mut().circuit += t_dom.elapsed().as_secs_f64();
            r?;
        }
        if let Some(mut mag) = self.domains.take_typed::<MagRuntime>() {
            let sched = MultiRateSchedule::plan(t0, dt, self.substeps.mag_dt, &mut self.mr.mag_acc);
            let t_dom = std::time::Instant::now();
            let ran = !matches!(sched, MultiRateSchedule::Skip);
            let r = match sched {
                MultiRateSchedule::Skip => Ok(()),
                MultiRateSchedule::Run { t_start, dt_sub, n, is_coarse } => {
                    let mut res = Ok(());
                    for k in 0..n {
                        let t_sub = t_start + k as f64 * dt_sub;
                        res = mag.step_transient(
                            t_sub,
                            dt_sub,
                            &mut self.sim,
                            self.domains.get_typed::<CircuitRt>().map(|r| &r.circuit),
                        );
                        if res.is_err() {
                            break;
                        }
                        mag.commit_step(dt_sub);
                    }
                    if res.is_ok()
                        && let Some(th) = self.domains.get_mut_typed::<ThermalRt>()
                    {
                        let dt_heat = if is_coarse { dt_sub } else { dt };
                        mag.push_heat_to_thermal(th, dt_heat);
                    }
                    res
                }
            };
            self.domains.put_typed(mag);
            if ran {
                self.sim.domain_timers_mut().magnetics += t_dom.elapsed().as_secs_f64();
            }
            r?;
        }
        if !matches!(gas_sched, MultiRateSchedule::Skip) {
            let t_dom = std::time::Instant::now();
            let r = gas_sched.for_each(|k, n, _, dt_sub, _| self.gas_step_ex(dt_sub, need_outputs && k + 1 == n));
            self.sim.domain_timers_mut().gas += t_dom.elapsed().as_secs_f64();
            r?;
            if self.gas().is_some_and(|g| g.has_fuel_cell_links()) {
                let states = self.gas().unwrap().fuel_cell_states();
                if let Some(rt) = self.domains.get_mut_typed::<CircuitRt>() {
                    rt.set_echem_fc_gas_states(&states);
                }
            }
        }

        // Synchronous CFD steps (and cloud drag refresh on multi-rate Skip steps); async GPU CFD
        // steps have already been dispatched upfront before Wave-A CPU execution.
        if cfd_needs_rem {
            let t_dom = std::time::Instant::now();
            let cfd_r: Result<(), String> = match cfd_sched {
                MultiRateSchedule::Skip => {
                    if let Some(cfd) = self.domains.get_mut_typed::<CfdRt>() {
                        let mech_dt = self.substeps.mech_dt;
                        let dt_drag = if MultiRateSchedule::is_substep(dt, mech_dt) {
                            dt / MultiRateSchedule::sub_count(dt, mech_dt) as f64
                        } else {
                            dt
                        };
                        cfd.refresh_cloud_drag(&mut self.sim, dt_drag);
                    }
                    Ok(())
                }
                MultiRateSchedule::Run { t_start, dt_sub, n, .. } => {
                    let mut res = Ok(());
                    for k in 0..n {
                        res = self.cfd_step(t_start + k as f64 * dt_sub, dt_sub);
                        if res.is_err() {
                            break;
                        }
                    }
                    res
                }
            };
            self.sim.domain_timers_mut().cfd += t_dom.elapsed().as_secs_f64();
            cfd_r?;
        }
        if !matches!(sph_sched, MultiRateSchedule::Skip) {
            let t_dom = std::time::Instant::now();
            let r = sph_sched.for_each(|_, _, t_sub, dt_sub, _| self.sph_step(t_sub, dt_sub));
            self.sim.domain_timers_mut().sph += t_dom.elapsed().as_secs_f64();
            r?;
        }
        if !matches!(mpm_sched, MultiRateSchedule::Skip) {
            let t_dom = std::time::Instant::now();
            let r = mpm_sched.for_each(|_, _, _, dt_sub, _| self.mpm_step(dt_sub));
            self.sim.domain_timers_mut().mpm += t_dom.elapsed().as_secs_f64();
            r?;
        }

        if !matches!(refrig_sched, MultiRateSchedule::Skip) {
            let t_dom = std::time::Instant::now();
            let r = refrig_sched.for_each(|k, n, t_sub, dt_sub, is_coarse| {
                let publish = is_coarse || (k + 1 == n && thermal_will_run);
                self.refrig_step_publish(t_sub, dt_sub, publish)
            });
            self.sim.domain_timers_mut().refrig += t_dom.elapsed().as_secs_f64();
            r?;
        }

        if !matches!(hyd_sched, MultiRateSchedule::Skip) {
            let t_dom = std::time::Instant::now();
            let r = hyd_sched.for_each(|k, n, t_sub, dt_sub, is_coarse| {
                let publish = is_coarse || (k + 1 == n && thermal_will_run);
                self.hyd_step_publish_ex(t_sub, dt_sub, publish, need_outputs && k + 1 == n)
            });
            self.sim.domain_timers_mut().hydraulics += t_dom.elapsed().as_secs_f64();
            r?;
        }

        Ok(())
    }

    fn step_inner<F>(
        &mut self,
        dt: f64,
        has_substep_observer: bool,
        on_substep: F,
        mut stats: Option<&mut WaveStats>,
        need_outputs: bool,
    ) -> Result<(), String>
    where
        F: FnMut(&mut Self, f64),
    {
        let step_t0 = std::time::Instant::now();
        self.sim.begin_whole_step();
        let t0 = self.sim.time() + self.mr.mech_acc;
        if self.interactive && !self.initial_checkpoint_attempted && t0 == 0.0 && self.mr.mech_steps_taken == 0 {
            self.capture_initial_state();
        }
        self.mr.last_dt = dt;
        let mut step_event = false;
        let n_term_before = self.sim.newton_terminated();

        let run_control = MultiRateSchedule::plan_coarse_only(
            dt,
            self.substeps.control_dt,
            &mut self.mr.control_acc,
            &mut self.mr.control_started,
        );
        if run_control && self.domains.has(DomainId::Control) {
            let t_dom = std::time::Instant::now();
            if self.control().is_some_and(|c| c.will_sample_at(t0)) {
                self.flush_deferred_outputs();
            }
            if let Some(mut ctl) = self.domains.take_typed::<CtlRt>() {
                let r = ctl.step(self, t0);
                let fired = ctl.take_fired_transitions();
                self.domains.put_typed(ctl);
                if fired > 0 {
                    self.mr.events_localized += fired;
                    step_event = true;
                    self.arm_zoh_order_drop();
                }
                self.sim.domain_timers_mut().control += t_dom.elapsed().as_secs_f64();
                r?;
            }
        }
        let eff_need_outputs = need_outputs || self.has_step_probe_readers_at(dt, t0 + dt);

        // Snapshot motor shaft predictions for post-step Sadjina (2017) power-bond residual check.
        let mut motor_bonds: Vec<(MotorLink, f64, f64, f64)> = Vec::new();
        let track_power_bond = self.substeps.use_power_bond() || self.substeps.rt_jacobi_circuit;

        let thermal_dt = self.substeps.thermal_dt;
        let thermal_coarse = MultiRateSchedule::is_superstep(dt, thermal_dt);
        let thermal_sub = MultiRateSchedule::is_substep(dt, thermal_dt);
        let thermal_will_run =
            self.domains.has(DomainId::Thermal) && MultiRateSchedule::will_run(dt, thermal_dt, self.mr.thermal_acc);

        let strong = self.cfd_strong();
        let mut async_cfd_pending: Option<(f64, f64)> = None;

        // -----------------------------------------------------------------------------------------
        // Wave A (GPU Helper Overlap + Disjoint Pre-Chrono CPU Parallel DAG)
        //
        // 1. Launch ALL non-blocking GPU helpers upfront (async CFD, MPM, VBD) so their helper
        //    processes run concurrently with CPU domains; collect replies and apply Chrono loads
        //    in exact deterministic domain order.
        // 2. Gather pure-Rust pre-Chrono CPU domains (`circuit`, `valvetrain + gas`, `sph`,
        //    `refrig`, `hyd`) at `t0`, overlap disjoint solves via the persistent bounded Rayon
        //    wave pool under `thread_budget()`, and scatter deterministically after join.
        // -----------------------------------------------------------------------------------------
        let budget = crate::run::thread_budget();
        let has_circuit = self.domains.has(DomainId::Circuit);
        let has_mag = self.domains.has(DomainId::Mag);
        let has_gas = self.domains.has(DomainId::Gas) || self.domains.has(DomainId::Valvetrain);
        let has_cfd_a = !strong && self.domains.has(DomainId::Cfd);
        let has_sph = self.domains.has(DomainId::Sph);
        let has_refrig = self.domains.has(DomainId::Refrig);
        let has_hyd = self.domains.has(DomainId::Hyd);
        let hyd_uses_circuit = self.hyd().is_some_and(|h| h.has_circuit_coupling());
        let hyd_uses_gas = self.hyd().is_some_and(|h| h.has_gas_coupling());
        let hyd_uses_fluid = self.hyd().is_some_and(|h| h.has_fluid_domain_coupling());

        let mech_will_run =
            !self.mech_superstep_active(dt) || MultiRateSchedule::will_run(dt, self.substeps.mech_dt, self.mr.mech_acc);
        let (dt_tol_cfg, _v_imp_cfg, tol_e) = self.substeps.accuracy_tols();

        // Launch non-blocking GPU helpers upfront before CPU Wave-A work begins.
        let mut cfd_sched = MultiRateSchedule::Skip;
        let mut cfd_needs_rem = false;
        if has_cfd_a {
            let try_async = self.substeps.use_async_cfd()
                && self.cfd().is_some_and(|c| c.can_pipeline_async() && c.max_added_mass_ratio() < 0.8);
            cfd_sched = MultiRateSchedule::plan_start_immediate(
                t0,
                dt,
                self.substeps.cfd_dt,
                &mut self.mr.cfd_acc,
                &mut self.mr.cfd_started,
            );
            if try_async
                && let MultiRateSchedule::Run { t_start, dt_sub, n: 1, .. } = cfd_sched
                && let Some(mut cfd) = self.domains.take_typed::<CfdRt>()
            {
                let t_dom = std::time::Instant::now();
                let r = cfd.begin_async_step_with_thermal(
                    &mut self.sim,
                    self.domains.get_typed::<ThermalRt>(),
                    t_start,
                    dt_sub,
                );
                self.domains.put_typed(cfd);
                self.sim.domain_timers_mut().cfd += t_dom.elapsed().as_secs_f64();
                if r? {
                    async_cfd_pending = Some((t_start + dt_sub, dt_sub));
                    cfd_sched = MultiRateSchedule::Skip;
                } else {
                    cfd_needs_rem = true;
                }
            } else {
                cfd_needs_rem = true;
            }
        }

        let mut mpm_sched = self
            .domains
            .get_typed::<MpmRt>()
            .map(|mpm| mpm_mr_plan(mpm, t0, dt, self.substeps.mpm_dt))
            .unwrap_or(MultiRateSchedule::Skip);
        let mut mpm_pending: Option<MpmPendingStep> = None;
        if let MultiRateSchedule::Run { dt_sub, n: 1, .. } = mpm_sched
            && self.domains.get_typed::<MpmRt>().is_some_and(|m| m.has_gpu_helper())
            && let Some(mut mpm) = self.domains.take_typed::<MpmRt>()
        {
            let t_dom = std::time::Instant::now();
            let r = mpm.begin_step(&mut self.sim, dt_sub);
            self.domains.put_typed(mpm);
            self.sim.domain_timers_mut().mpm += t_dom.elapsed().as_secs_f64();
            mpm_pending = Some(r?);
            mpm_sched = MultiRateSchedule::Skip;
        }

        let mut vbd_pending: Option<VbdPendingStep> = None;
        if !strong
            && !self.sim.is_pure_clock()
            && mech_will_run
            && self.domains.get_typed::<VbdRt>().is_some_and(|v| v.has_gpu_helper())
            && let Some(mut vbd) = self.domains.take_typed::<VbdRt>()
        {
            let vbd_dt = if self.mech_superstep_active(dt) { self.mr.mech_acc + dt } else { dt };
            let t_dom = std::time::Instant::now();
            let r = vbd.begin_pre_step(&mut self.sim, vbd_dt);
            self.domains.put_typed(vbd);
            self.sim.domain_timers_mut().vbd += t_dom.elapsed().as_secs_f64();
            match r {
                Ok(p) => vbd_pending = Some(p),
                Err(e) => {
                    self.cancel_pending_gpu_helpers(mpm_pending, None);
                    return Err(e);
                }
            }
        }

        // Strictly RT-gated Jacobi staggered `Circuit || Chrono` in Wave B:
        // enabled ONLY when `substeps.rt_jacobi_circuit` is set (exclusive to `rt_fast_profile`),
        // NEVER in Regular / Opt / MC studies, and auto-falling back to Gauss-Seidel whenever the
        // Sadjina power-bond residual exceeds `tol_e`.
        let can_jacobi_circuit = self.substeps.rt_jacobi_circuit
            && budget >= 2
            && has_circuit
            && !has_mag
            && !hyd_uses_circuit
            && !strong
            && !has_substep_observer
            && !self.sim.is_pure_clock()
            && mech_will_run
            && self.mr.power_bond_last_eps <= tol_e;

        // Resolve multi-rate schedules for gas, SPH, refrig, and hydraulics once for this macro step.
        // When Chrono mechanics supersteps (`mech_dt > dt`), keep `gas` + `valvetrain` aligned to
        // at least `mech_dt` so `gas::net::Runtime::advance` integrates across its internal CFL
        // substeps with smooth crank extrapolation `th0 + w0*tau + 0.5*a0*tau^2`.
        let eff_gas_dt = if self.mech_superstep_active(dt) {
            self.substeps.gas_dt.max(self.substeps.mech_dt)
        } else {
            self.substeps.gas_dt
        };
        let gas_sched = if has_gas {
            MultiRateSchedule::plan(t0, dt, eff_gas_dt, &mut self.mr.gas_acc)
        } else {
            MultiRateSchedule::Skip
        };
        let sph_sched = if let Some(sph_rt) = self.domains.get_mut_typed::<SphRt>() {
            MultiRateSchedule::plan(t0, dt, self.substeps.sph_dt, &mut sph_rt.mr_acc)
        } else {
            MultiRateSchedule::Skip
        };
        let refrig_sched = if has_refrig {
            MultiRateSchedule::plan(t0, dt, self.substeps.refrig_dt, &mut self.mr.refrig_acc)
        } else {
            MultiRateSchedule::Skip
        };
        let hyd_sched = if has_hyd {
            let hyd_dt = self.substeps.hyd_dt;
            let hyd_override = self.has_fixed_grid_domain()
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
            MultiRateSchedule::plan(t0, dt, effective_hyd_dt, &mut self.mr.hyd_acc)
        } else {
            MultiRateSchedule::Skip
        };

        let sph_single = match sph_sched {
            MultiRateSchedule::Run { t_start, dt_sub, n: 1, .. } => Some((t_start, dt_sub)),
            _ => None,
        };
        let gas_single_dt = match gas_sched {
            MultiRateSchedule::Run { dt_sub, n: 1, .. } => Some(dt_sub),
            _ => None,
        };
        let hyd_single = match hyd_sched {
            MultiRateSchedule::Run { t_start, dt_sub, n: 1, is_coarse } => Some((t_start, dt_sub, is_coarse)),
            _ => None,
        };

        // Gas (optionally bundled with Valvetrain) can extract whenever it has no wall-heat links
        // to the thermal network, no gas-inlet CFD coupling, no nozzles/FV nozzles, and no
        // hydraulic injector coupling.
        let gas_can_extract = gas_single_dt.is_some()
            && !self.cfd().is_some_and(|c| c.has_gas_inlets())
            && self.gas().is_some_and(|g| {
                !g.has_thermal_coupling()
                    && !g.has_fuel_cell_links()
                    && g.fv.is_empty()
                    && g.nozzles.is_empty()
                    && (!has_hyd || !g.net.has_hyd_coupling())
            });
        let circ_wave_a = has_circuit && !can_jacobi_circuit;
        let circ_can_extract = circ_wave_a
            && !has_mag
            && !hyd_uses_circuit
            && !self.circuit().is_some_and(|c| c.has_live_fuel_cell_gas() || c.has_echem_thermal());
        let sph_can_extract = sph_single.is_some() && !self.sph().is_some_and(|s| s.has_liquid_inlets());
        let refrig_can_extract = !matches!(refrig_sched, MultiRateSchedule::Skip)
            && !self.domains.has(DomainId::Thermal)
            && self.refrig().is_some_and(|r| r.pure);
        let hyd_can_extract = hyd_single.is_some() && !hyd_uses_circuit && !hyd_uses_gas && !hyd_uses_fluid;

        let has_remaining_peers = has_mag
            || cfd_needs_rem
            || !matches!(mpm_sched, MultiRateSchedule::Skip)
            || (has_gas && !gas_can_extract && !matches!(gas_sched, MultiRateSchedule::Skip))
            || (has_sph && !sph_can_extract && !matches!(sph_sched, MultiRateSchedule::Skip))
            || (has_refrig && !refrig_can_extract && !matches!(refrig_sched, MultiRateSchedule::Skip))
            || (has_hyd && !hyd_can_extract && !matches!(hyd_sched, MultiRateSchedule::Skip))
            || (circ_wave_a && !circ_can_extract);

        let independent_wave_a_tasks = (has_remaining_peers as usize)
            + (sph_can_extract as usize)
            + (gas_can_extract as usize)
            + (circ_can_extract as usize)
            + (refrig_can_extract as usize)
            + (hyd_can_extract as usize);

        let mut overlap_sph = false;
        let mut overlap_gas = false;
        let mut overlap_hyd = false;
        let mut overlap_refrig = false;
        let mut overlap_circuit = false;
        if budget >= 2 && independent_wave_a_tasks >= 2 {
            // Reserve 1 slot for `step_wave_a_remaining` whenever remaining peers exist OR when
            // more independent tasks exist than `budget` (so un-extracted tasks execute on main).
            let mut slots = usize::from(has_remaining_peers || independent_wave_a_tasks > budget);
            if sph_can_extract && slots < budget {
                overlap_sph = true;
                slots += 1;
            }
            if gas_can_extract && slots < budget {
                overlap_gas = true;
                slots += 1;
            }
            if hyd_can_extract && slots < budget {
                overlap_hyd = true;
                slots += 1;
            }
            if refrig_can_extract && slots < budget {
                overlap_refrig = true;
                slots += 1;
            }
            if circ_can_extract && slots < budget {
                overlap_circuit = true;
            }
        }
        let wave_a_pool = if overlap_sph || overlap_gas || overlap_hyd || overlap_refrig || overlap_circuit {
            wave_rayon_pool(budget)
        } else {
            None
        };

        let mut circ_taken: Option<Box<CircuitRt>> = None;
        let mut circ_w_bar: Vec<f64> = Vec::new();
        let mut circ_w_start: Vec<f64> = Vec::new();
        let mut circ_wave_secs = 0.0_f64;
        if wave_a_pool.is_some()
            && overlap_circuit
            && let Some(mut rt) = self.domains.take_typed::<CircuitRt>()
        {
            let t_g = std::time::Instant::now();
            let (wb, ws) = prepare_circuit_motors(&mut self.sim, &mut rt, dt, self.substeps.any_active());
            circ_wave_secs += t_g.elapsed().as_secs_f64();
            circ_w_bar = wb;
            circ_w_start = ws;
            circ_taken = Some(rt);
        }

        let mut vt_taken: Option<Box<VtRt>> = None;
        let mut gas_taken: Option<Box<GasRt>> = None;
        let mut gas_dt_taken: f64 = dt;
        let mut gas_wave_secs = 0.0_f64;
        if wave_a_pool.is_some()
            && overlap_gas
            && let Some(dt_g) = gas_single_dt
            && let Some(mut g) = self.domains.take_typed::<GasRt>()
        {
            let t_g = std::time::Instant::now();
            if let Some(mut vt) = self.domains.take_typed::<VtRt>() {
                vt.prepare_wave_a(&mut self.sim, dt_g);
                vt_taken = Some(vt);
            }
            g.net.gather_sim_kinematics(&mut self.sim);
            gas_wave_secs += t_g.elapsed().as_secs_f64();
            gas_dt_taken = dt_g;
            gas_taken = Some(g);
        }

        let mut sph_taken: Option<Box<SphRt>> = None;
        let mut sph_field = false;
        let mut sph_t_taken = t0;
        let mut sph_dt_taken = dt;
        let mut sph_wave_secs = 0.0_f64;
        if wave_a_pool.is_some()
            && overlap_sph
            && let Some((t_s, dt_s)) = sph_single
            && let Some(mut sph_rt) = self.domains.take_typed::<SphRt>()
        {
            let t_g = std::time::Instant::now();
            sph_field = sph_rt.prepare_step(&mut self.sim, self.domains.get_typed::<ThermalRt>(), t_s, dt_s);
            sph_wave_secs += t_g.elapsed().as_secs_f64();
            sph_t_taken = t_s;
            sph_dt_taken = dt_s;
            sph_taken = Some(sph_rt);
        }

        let mut refrig_taken: Option<Box<RefRt>> = None;
        let mut refrig_wave_secs = 0.0_f64;
        if wave_a_pool.is_some()
            && overlap_refrig
            && let Some(r_rt) = self.domains.take_typed::<RefRt>()
        {
            refrig_taken = Some(r_rt);
        }

        let mut hyd_taken: Option<Box<HydRt>> = None;
        let mut hyd_t_taken = t0;
        let mut hyd_dt_taken = dt;
        let mut hyd_publish = false;
        let mut hyd_wave_secs = 0.0_f64;
        let mut hyd_prep_err: Option<String> = None;
        if wave_a_pool.is_some()
            && overlap_hyd
            && let Some((t_h, dt_h, is_coarse_h)) = hyd_single
            && let Some(mut h_rt) = self.domains.take_typed::<HydRt>()
        {
            let t_g = std::time::Instant::now();
            match h_rt.prepare_wave_a(&mut self.sim, self.domains.get_typed::<ThermalRt>(), t_h, dt_h) {
                Ok(()) => {
                    hyd_wave_secs += t_g.elapsed().as_secs_f64();
                    hyd_t_taken = t_h;
                    hyd_dt_taken = dt_h;
                    hyd_publish = is_coarse_h || thermal_will_run;
                    hyd_taken = Some(h_rt);
                }
                Err(e) => {
                    self.domains.put_typed(h_rt);
                    hyd_prep_err = Some(e);
                }
            }
        }
        if let Some(e) = hyd_prep_err {
            if let Some(rt) = circ_taken {
                self.domains.put_typed(rt);
            }
            if let Some(vt) = vt_taken {
                self.domains.put_typed(vt);
            }
            if let Some(g) = gas_taken {
                self.domains.put_typed(g);
            }
            if let Some(sph) = sph_taken {
                self.domains.put_typed(sph);
            }
            if let Some(r) = refrig_taken {
                self.domains.put_typed(r);
            }
            self.cancel_pending_gpu_helpers(mpm_pending.take(), vbd_pending.take());
            return Err(e);
        }

        let gas_sched_rem = if gas_taken.is_some() { MultiRateSchedule::Skip } else { gas_sched };
        let sph_sched_rem = if sph_taken.is_some() { MultiRateSchedule::Skip } else { sph_sched };
        let refrig_sched_rem = if refrig_taken.is_some() { MultiRateSchedule::Skip } else { refrig_sched };
        let hyd_sched_rem = if hyd_taken.is_some() { MultiRateSchedule::Skip } else { hyd_sched };
        let skip_circuit_rem = can_jacobi_circuit || circ_taken.is_some();

        let needs_remaining = has_remaining_peers
            || !skip_circuit_rem && has_circuit
            || !matches!(gas_sched_rem, MultiRateSchedule::Skip)
            || !matches!(sph_sched_rem, MultiRateSchedule::Skip)
            || !matches!(refrig_sched_rem, MultiRateSchedule::Skip)
            || !matches!(hyd_sched_rem, MultiRateSchedule::Skip);

        let mut circ_res: Result<(), String> = Ok(());
        let mut gas_res: Result<(), String> = Ok(());
        let mut refrig_res: Result<(), String> = Ok(());
        let mut hyd_res: Result<(), String> = Ok(());
        let mut main_res: Result<(), String> = Ok(());
        let mut sph_panic: Option<String> = None;

        if let Some(pool) = wave_a_pool {
            if let Some(st) = stats.as_deref_mut() {
                st.wave_a_overlaps += 1;
            }
            #[derive(Clone, Copy, PartialEq, Eq)]
            enum WaveAMain {
                Remaining,
                Circuit,
                Hyd,
                Refrig,
                Gas,
                Sph,
            }
            let main_task = if needs_remaining {
                WaveAMain::Remaining
            } else if circ_taken.is_some() {
                WaveAMain::Circuit
            } else if hyd_taken.is_some() {
                WaveAMain::Hyd
            } else if refrig_taken.is_some() {
                WaveAMain::Refrig
            } else if gas_taken.is_some() {
                WaveAMain::Gas
            } else {
                WaveAMain::Sph
            };
            let has_main_rem = main_task == WaveAMain::Remaining;

            // Partition thread budget cleanly across active multi-threaded Wave-A domains (SPH, Gas, Mag)
            // while reserving 1 thread for each single-threaded peer so cores are never oversubscribed.
            let n_fixed_1t = (circ_taken.is_some() as usize)
                + (hyd_taken.is_some() as usize)
                + (refrig_taken.is_some() as usize)
                + ((has_main_rem && !has_mag) as usize);
            let n_mt =
                (sph_taken.is_some() as usize) + (gas_taken.is_some() as usize) + ((has_main_rem && has_mag) as usize);
            let pool_for_mt = budget.saturating_sub(n_fixed_1t).max(1);
            let per_mt = if n_mt > 0 { (pool_for_mt / n_mt).max(1) } else { 1 };
            let sph_budget = if sph_taken.is_some() { per_mt } else { 1 };
            let gas_budget = if gas_taken.is_some() { per_mt } else { 1 };
            let main_budget = if has_main_rem && has_mag { per_mt } else { 1 };

            let mut sph_task = sph_taken.as_mut().map(|rt| (rt, &mut sph_panic, &mut sph_wave_secs));
            let mut circ_task = circ_taken.as_mut().map(|rt| (rt, &mut circ_res, &mut circ_wave_secs));
            let mut gas_task = gas_taken.as_mut().map(|rt| (vt_taken.as_mut(), rt, &mut gas_res, &mut gas_wave_secs));
            let mut refrig_task = refrig_taken.as_mut().map(|rt| (rt, &mut refrig_res, &mut refrig_wave_secs));
            let mut hyd_task = hyd_taken.as_mut().map(|rt| (rt, &mut hyd_res, &mut hyd_wave_secs));

            pool.in_place_scope(|s| {
                if main_task != WaveAMain::Sph
                    && let Some((sph_rt, sph_panic_slot, sph_time_slot)) = sph_task.take()
                {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            crate::run::with_thread_budget(Some(sph_budget), || sph_rt.solve_step(sph_dt_taken));
                        }));
                        *sph_time_slot += t_s.elapsed().as_secs_f64();
                        if r.is_err() {
                            *sph_panic_slot = Some("SPH Wave A thread panicked".into());
                        }
                    });
                }
                if main_task != WaveAMain::Gas
                    && let Some((vt_opt, gas_rt, gas_res_slot, gas_time_slot)) = gas_task.take()
                {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        *gas_res_slot = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            crate::run::with_thread_budget(Some(gas_budget), || {
                                if let Some(vt) = vt_opt {
                                    vt.solve_wave_a(gas_dt_taken, Some(gas_rt.as_mut()))?;
                                }
                                let r = gas_rt.net.advance_ex(gas_dt_taken, eff_need_outputs);
                                if r.is_ok() {
                                    gas_rt.set_outputs_dirty(!eff_need_outputs);
                                }
                                r
                            })
                        }))
                        .unwrap_or_else(|_| Err("gas Wave A thread panicked".into()));
                        *gas_time_slot += t_s.elapsed().as_secs_f64();
                    });
                }
                if main_task != WaveAMain::Hyd
                    && let Some((hyd_rt, hyd_res_slot, hyd_time_slot)) = hyd_task.take()
                {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        *hyd_res_slot = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            hyd_rt.solve_wave_a(hyd_t_taken, hyd_dt_taken, eff_need_outputs)
                        }))
                        .unwrap_or_else(|_| Err("hydraulics Wave A thread panicked".into()));
                        *hyd_time_slot += t_s.elapsed().as_secs_f64();
                    });
                }
                if main_task != WaveAMain::Refrig
                    && let Some((ref_rt, refrig_res_slot, refrig_time_slot)) = refrig_task.take()
                {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        *refrig_res_slot = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut inert = crate::chrono::Sim::inert();
                            refrig_sched
                                .for_each(|_, _, t_sub, dt_sub, _| {
                                    ref_rt.step_publish(&mut inert, None, t_sub, dt_sub, false)
                                })
                                .map(|_| ())
                        }))
                        .unwrap_or_else(|_| Err("refrigerant Wave A thread panicked".into()));
                        *refrig_time_slot += t_s.elapsed().as_secs_f64();
                    });
                }
                if main_task != WaveAMain::Circuit
                    && let Some((circ_rt, circ_res_slot, circ_time_slot)) = circ_task.take()
                {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        *circ_res_slot = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            circ_rt.step_ex(dt, eff_need_outputs)
                        }))
                        .unwrap_or_else(|_| Err("circuit Wave A thread panicked".into()));
                        *circ_time_slot += t_s.elapsed().as_secs_f64();
                    });
                }

                match main_task {
                    WaveAMain::Remaining => {
                        main_res = crate::run::with_thread_budget(Some(main_budget), || {
                            self.step_wave_a_remaining(
                                t0,
                                dt,
                                skip_circuit_rem,
                                gas_sched_rem,
                                cfd_needs_rem,
                                cfd_sched,
                                sph_sched_rem,
                                mpm_sched,
                                refrig_sched_rem,
                                hyd_sched_rem,
                                thermal_will_run,
                                track_power_bond,
                                eff_need_outputs,
                                &mut motor_bonds,
                                &mut step_event,
                            )
                        });
                    }
                    WaveAMain::Circuit => {
                        if let Some((circ_rt, circ_res_slot, circ_time_slot)) = circ_task.take() {
                            let t_s = std::time::Instant::now();
                            *circ_res_slot = circ_rt.step_ex(dt, eff_need_outputs);
                            *circ_time_slot += t_s.elapsed().as_secs_f64();
                        }
                    }
                    WaveAMain::Hyd => {
                        if let Some((hyd_rt, hyd_res_slot, hyd_time_slot)) = hyd_task.take() {
                            let t_s = std::time::Instant::now();
                            *hyd_res_slot = hyd_rt.solve_wave_a(hyd_t_taken, hyd_dt_taken, eff_need_outputs);
                            *hyd_time_slot += t_s.elapsed().as_secs_f64();
                        }
                    }
                    WaveAMain::Refrig => {
                        if let Some((ref_rt, refrig_res_slot, refrig_time_slot)) = refrig_task.take() {
                            let t_s = std::time::Instant::now();
                            let mut inert = crate::chrono::Sim::inert();
                            *refrig_res_slot = refrig_sched
                                .for_each(|_, _, t_sub, dt_sub, _| {
                                    ref_rt.step_publish(&mut inert, None, t_sub, dt_sub, false)
                                })
                                .map(|_| ());
                            *refrig_time_slot += t_s.elapsed().as_secs_f64();
                        }
                    }
                    WaveAMain::Gas => {
                        if let Some((vt_opt, gas_rt, gas_res_slot, gas_time_slot)) = gas_task.take() {
                            let t_s = std::time::Instant::now();
                            *gas_res_slot = crate::run::with_thread_budget(Some(gas_budget), || {
                                if let Some(vt) = vt_opt {
                                    vt.solve_wave_a(gas_dt_taken, Some(gas_rt.as_mut()))?;
                                }
                                let r = gas_rt.net.advance_ex(gas_dt_taken, eff_need_outputs);
                                if r.is_ok() {
                                    gas_rt.set_outputs_dirty(!eff_need_outputs);
                                }
                                r
                            });
                            *gas_time_slot += t_s.elapsed().as_secs_f64();
                        }
                    }
                    WaveAMain::Sph => {
                        if let Some((sph_rt, _sph_panic_slot, sph_time_slot)) = sph_task.take() {
                            let t_s = std::time::Instant::now();
                            crate::run::with_thread_budget(Some(sph_budget), || sph_rt.solve_step(sph_dt_taken));
                            *sph_time_slot += t_s.elapsed().as_secs_f64();
                        }
                    }
                }
            });
        } else {
            main_res = self.step_wave_a_remaining(
                t0,
                dt,
                skip_circuit_rem,
                gas_sched_rem,
                cfd_needs_rem,
                cfd_sched,
                sph_sched_rem,
                mpm_sched,
                refrig_sched_rem,
                hyd_sched_rem,
                thermal_will_run,
                track_power_bond,
                eff_need_outputs,
                &mut motor_bonds,
                &mut step_event,
            );
        }

        // Deterministic Wave-A scatter after join barrier (strict sequential domain order).
        let wave_a_ok = circ_res.is_ok()
            && gas_res.is_ok()
            && refrig_res.is_ok()
            && hyd_res.is_ok()
            && main_res.is_ok()
            && sph_panic.is_none();

        if let Some(mut circ_rt) = circ_taken {
            let t_sc = std::time::Instant::now();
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
            self.domains.put_typed(circ_rt);
            self.sim.domain_timers_mut().circuit += circ_wave_secs + t_sc.elapsed().as_secs_f64();
        }
        if let Some(mut vt_rt) = vt_taken {
            let t_sc = std::time::Instant::now();
            if circ_res.is_ok() && gas_res.is_ok() {
                vt_rt.scatter_wave_a(&mut self.sim, gas_dt_taken);
            }
            self.domains.put_typed(vt_rt);
            self.sim.domain_timers_mut().gas += t_sc.elapsed().as_secs_f64();
        }
        if let Some(gas_rt) = gas_taken {
            let t_sc = std::time::Instant::now();
            if circ_res.is_ok() && gas_res.is_ok() {
                gas_rt.net.scatter_sim_loads(&mut self.sim, gas_dt_taken);
            }
            self.domains.put_typed(gas_rt);
            self.sim.domain_timers_mut().gas += gas_wave_secs + t_sc.elapsed().as_secs_f64();
        }
        if let Some(mut sph_rt) = sph_taken {
            let t_sc = std::time::Instant::now();
            if wave_a_ok {
                sph_rt.finish_step(
                    &mut self.sim,
                    self.domains.get_mut_typed::<ThermalRt>(),
                    sph_t_taken,
                    sph_dt_taken,
                    sph_field,
                );
            }
            self.domains.put_typed(sph_rt);
            self.sim.domain_timers_mut().sph += sph_wave_secs + t_sc.elapsed().as_secs_f64();
        }
        if let Some(ref_rt) = refrig_taken {
            self.domains.put_typed(ref_rt);
            self.sim.domain_timers_mut().refrig += refrig_wave_secs;
        }
        if let Some(mut hyd_rt) = hyd_taken {
            let t_sc = std::time::Instant::now();
            if wave_a_ok {
                hyd_rt.scatter_wave_a(
                    &mut self.sim,
                    self.domains.get_mut_typed::<ThermalRt>(),
                    hyd_dt_taken,
                    hyd_publish,
                );
            }
            self.domains.put_typed(hyd_rt);
            self.sim.domain_timers_mut().hydraulics += hyd_wave_secs + t_sc.elapsed().as_secs_f64();
        }
        if !wave_a_ok {
            self.cancel_pending_gpu_helpers(mpm_pending.take(), vbd_pending.take());
            circ_res?;
            gas_res?;
            refrig_res?;
            hyd_res?;
            main_res?;
            if let Some(e) = sph_panic {
                return Err(e);
            }
        }

        // Collect upfront-launched MPM GPU helper replies and apply reaction wrenches in deterministic order.
        if let Some(pending) = mpm_pending {
            let t_dom = std::time::Instant::now();
            let r = if let Some(mut mpm) = self.domains.take_typed::<MpmRt>() {
                let res = mpm.finish_step(&mut self.sim, pending);
                self.domains.put_typed(mpm);
                res
            } else {
                Ok(())
            };
            self.sim.domain_timers_mut().mpm += t_dom.elapsed().as_secs_f64();
            if let Err(e) = r {
                self.cancel_pending_gpu_helpers(None, vbd_pending);
                return Err(e);
            }
        }

        if self.domains.has(DomainId::Rom) {
            let t_dom = std::time::Instant::now();
            let r = self.domains.rom_before(&mut self.sim, dt);
            self.sim.domain_timers_mut().rom += t_dom.elapsed().as_secs_f64();
            if let Err(e) = r {
                self.cancel_pending_gpu_helpers(None, vbd_pending);
                return Err(e);
            }
        }
        if !self.mech_heat.is_empty() {
            crate::assemble::mech_heat_before(&mut self.mech_heat, &mut self.sim, t0);
        }
        if !self.electro.is_empty() {
            let mut th = self.domains.take_typed::<ThermalRt>();
            for ep in &self.electro {
                if ep.has_thermal_coupling() {
                    ep.push_joule_heat(&mut self.sim, th.as_deref_mut());
                }
            }
            if let Some(th) = th {
                self.domains.put_typed(th);
            }
            for ep in &self.electro {
                if ep.has_mech_coupling() {
                    ep.sync_mech_pre(&mut self.sim, t0 + dt)?;
                }
            }
        }
        if !self.pressure_links.is_empty() {
            self.flush_deferred_outputs();
            if let Err(e) = crate::assemble::update_pressure_links(self) {
                self.cancel_pending_gpu_helpers(None, vbd_pending);
                return Err(e);
            }
        }
        let gas_mech_pre = self.snapshot_gas_mech_pre(dt);
        let mut thermal_dt_run: Option<f64> = None;
        let mut circ_th_pre = None;
        if self.domains.has(DomainId::Thermal) {
            let t_dom = std::time::Instant::now();
            if thermal_coarse {
                if let MultiRateSchedule::Run { t_start, dt_sub: dt_th, .. } =
                    MultiRateSchedule::plan(t0, dt, thermal_dt, &mut self.mr.thermal_acc)
                {
                    thermal_dt_run = Some(dt_th);
                    circ_th_pre = self.snapshot_circuit_thermal_pre(thermal_dt_run);
                    if let Some(mut th) = self.domains.take_typed::<ThermalRt>() {
                        th.prepare_wave_b(
                            &mut self.sim,
                            self.domains.get_mut_typed::<CircuitRt>().map(|r| &mut r.circuit),
                            t_start,
                            dt_th,
                        );
                        self.domains.put_typed(th);
                    }
                }
            } else {
                thermal_dt_run = Some(dt);
                circ_th_pre = self.snapshot_circuit_thermal_pre(thermal_dt_run);
                if let Some(mut th) = self.domains.take_typed::<ThermalRt>() {
                    th.prepare_wave_b(
                        &mut self.sim,
                        self.domains.get_mut_typed::<CircuitRt>().map(|r| &mut r.circuit),
                        t0,
                        dt,
                    );
                    self.domains.put_typed(th);
                }
            }
            if thermal_dt_run.is_some() {
                self.sim.domain_timers_mut().thermal += t_dom.elapsed().as_secs_f64();
            }
        }

        // Collect upfront-launched VBD GPU helper replies and apply reaction wrenches right before Wave B.
        let mut vbd_pre_done = false;
        if let Some(pending) = vbd_pending {
            let t_dom = std::time::Instant::now();
            let r = if let Some(mut vbd) = self.domains.take_typed::<VbdRt>() {
                let res = vbd.finish_pre_step(&mut self.sim, pending);
                self.domains.put_typed(vbd);
                res
            } else {
                Ok(())
            };
            self.sim.domain_timers_mut().vbd += t_dom.elapsed().as_secs_f64();
            r?;
            vbd_pre_done = true;
        }

        // -----------------------------------------------------------------------------------------
        // Wave B (Universal Thermal || [RT-Gated Jacobi Circuit] || Chrono Mechanics)
        //
        // * Bit-identical Thermal || Chrono: enabled for EVERY coupled model where `th.surfs.is_empty()`
        //   (including all electro-thermal `attach`, CFD/gas/SPH/refrig/hyd/mag `ext`, `pumps`,
        //   structural-FEA + thermal, fixed-step, substepped, and Söderlind H211b adaptive thermal!).
        //   `prepare_wave_b` already snapshotted pumps & circuit losses before Wave B; `solve_isolated`
        //   touches zero Chrono/Circuit borrows; `scatter_wave_b` writes back temperatures after join.
        // * RT-gated FEA-thermal (`!th.surfs.is_empty()`) & Jacobi `Circuit || Chrono`: enabled ONLY
        //   when `substeps.rt_jacobi_circuit` is active (`rt_fast_profile`) and `power_bond_last_eps <= tol_e`.
        // -----------------------------------------------------------------------------------------
        self.sync_vbd_thermal_before();
        let thermal_wave_b_eligible = thermal_dt_run.is_some()
            && !strong
            && !has_substep_observer
            && !self.sim.is_pure_clock()
            && mech_will_run
            && budget >= 2
            && !crate::assemble::mech_heat_has_thermal(&self.mech_heat)
            && !self.vbd().is_some_and(|v| v.has_thermal_coupling())
            && !self.electro.iter().any(|e| e.has_thermal_coupling())
            && !self.circuit().is_some_and(|c| c.has_echem_thermal())
            && self.thermal().is_some_and(|th| {
                !th.pure
                    && (th.surfs.is_empty()
                        || (self.substeps.rt_jacobi_circuit && self.mr.power_bond_last_eps <= tol_e))
            });
        let run_wb_circuit = can_jacobi_circuit;
        let run_wb_thermal = thermal_wave_b_eligible && (!run_wb_circuit || budget >= 3);
        let wave_b_pool = if run_wb_circuit || run_wb_thermal { wave_rayon_pool(budget) } else { None };

        let mut thermal_done_in_wave_b = false;

        if let Some(pool) = wave_b_pool {
            if let Some(st) = stats.as_deref_mut() {
                st.wave_b_overlaps += 1;
                if run_wb_circuit {
                    st.wave_b_jacobi_circuit += 1;
                }
            }

            let mut wb_circ_taken: Option<Box<CircuitRt>> = None;
            let mut wb_circ_w_bar: Vec<f64> = Vec::new();
            let mut wb_circ_w_start: Vec<f64> = Vec::new();
            let mut wb_circ_secs = 0.0_f64;
            if run_wb_circuit && let Some(mut rt) = self.domains.take_typed::<CircuitRt>() {
                let t_g = std::time::Instant::now();
                let (wb, ws) = prepare_circuit_motors(&mut self.sim, &mut rt, dt, self.substeps.any_active());
                wb_circ_secs += t_g.elapsed().as_secs_f64();
                wb_circ_w_bar = wb;
                wb_circ_w_start = ws;
                wb_circ_taken = Some(rt);
            }

            let mut wb_th_taken: Option<Box<ThermalRt>> = None;
            let mut wb_dt_th = 0.0;
            let mut wb_th_secs = 0.0_f64;
            let use_adapt_th = self.substeps.use_adaptive_thermal();
            let mut wb_h_cur_init = self.mr.thermal_dt_cur;
            if run_wb_thermal
                && let Some(dt_th) = thermal_dt_run
                && let Some(th) = self.domains.take_typed::<ThermalRt>()
            {
                wb_dt_th = dt_th;
                if use_adapt_th && wb_h_cur_init <= 0.0 && thermal_dt > 0.0 && thermal_dt < dt_th {
                    wb_h_cur_init = thermal_dt;
                }
                wb_th_taken = Some(th);
            }

            let mut wb_circ_res: Result<(), String> = Ok(());
            let mut wb_th_out = WaveBThermalOut::Ok { steps: 0, min_h: 0.0, max_h: 0.0, h_cur: wb_h_cur_init };

            let wb_circ_ref = wb_circ_taken.as_mut();
            let wb_circ_res_slot = &mut wb_circ_res;
            let wb_circ_time_slot = &mut wb_circ_secs;
            let wb_th_ref = wb_th_taken.as_mut();
            let wb_th_out_slot = &mut wb_th_out;
            let wb_th_time_slot = &mut wb_th_secs;

            let chrono_res = pool.in_place_scope(|s| {
                let wb_circ_res_slot = wb_circ_res_slot;
                let wb_circ_time_slot = wb_circ_time_slot;
                let wb_th_out_slot = wb_th_out_slot;
                let wb_th_time_slot = wb_th_time_slot;
                if let Some(circ_rt) = wb_circ_ref {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        *wb_circ_res_slot = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            circ_rt.step_ex(dt, eff_need_outputs)
                        }))
                        .unwrap_or_else(|_| Err("circuit Wave B Jacobi thread panicked".into()));
                        *wb_circ_time_slot += t_s.elapsed().as_secs_f64();
                    });
                }
                if let Some(th_ref) = wb_th_ref {
                    s.spawn(move |_| {
                        let t_s = std::time::Instant::now();
                        *wb_th_out_slot =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> WaveBThermalOut {
                                if use_adapt_th {
                                    let mut h_cur = wb_h_cur_init;
                                    match th_ref.solve_isolated(
                                        t0 + dt,
                                        wb_dt_th,
                                        Some((dt_tol_cfg, &mut h_cur)),
                                        eff_need_outputs,
                                    ) {
                                        Ok((steps, min_h, max_h)) => WaveBThermalOut::Ok { steps, min_h, max_h, h_cur },
                                        Err(e) => WaveBThermalOut::Err(e),
                                    }
                                } else if thermal_sub {
                                    let n = MultiRateSchedule::sub_count(dt, thermal_dt);
                                    let dt_sub = wb_dt_th / n as f64;
                                    for k in 0..n {
                                        let t_sub = t0 + (k + 1) as f64 * dt_sub;
                                        let need_out = eff_need_outputs && k + 1 == n;
                                        if let Err(e) = th_ref.solve_isolated(t_sub, dt_sub, None, need_out) {
                                            return WaveBThermalOut::Err(e);
                                        }
                                    }
                                    WaveBThermalOut::Ok { steps: n as u64, min_h: dt_sub, max_h: dt_sub, h_cur: dt_sub }
                                } else {
                                    match th_ref.solve_isolated(t0 + dt, wb_dt_th, None, eff_need_outputs) {
                                        Ok((steps, min_h, max_h)) => {
                                            WaveBThermalOut::Ok { steps, min_h, max_h, h_cur: wb_dt_th }
                                        }
                                        Err(e) => WaveBThermalOut::Err(e),
                                    }
                                }
                            }))
                            .unwrap_or_else(|_| WaveBThermalOut::Err("thermal Wave B thread panicked".into()));
                        *wb_th_time_slot += t_s.elapsed().as_secs_f64();
                    });
                }
                self.chrono_step_with(dt, on_substep, vbd_pre_done)
            });

            // Deterministic Wave-B post-join scatter.
            if let Some(mut circ_rt) = wb_circ_taken {
                let t_sc = std::time::Instant::now();
                if wb_circ_res.is_ok() {
                    finish_circuit_scatter(
                        &mut self.sim,
                        &mut self.log,
                        &mut self.mr,
                        &mut circ_rt,
                        dt,
                        wb_circ_w_bar,
                        wb_circ_w_start,
                        track_power_bond,
                        &mut motor_bonds,
                        &mut step_event,
                    );
                }
                self.domains.put_typed(circ_rt);
                self.sim.domain_timers_mut().circuit += wb_circ_secs + t_sc.elapsed().as_secs_f64();
            }
            if let Some(th) = wb_th_taken {
                self.domains.put_typed(th);
            }
            chrono_res?;
            wb_circ_res?;
            if let Some((t_cfd1, dt_cfd)) = async_cfd_pending {
                self.finish_async_cfd(t_cfd1, dt_cfd)?;
            }
            if run_wb_thermal {
                match wb_th_out {
                    WaveBThermalOut::Ok { steps, min_h, max_h, h_cur } => {
                        let t_sc = std::time::Instant::now();
                        if let Some(mut th) = self.domains.take_typed::<ThermalRt>() {
                            th.scatter_wave_b(
                                &mut self.sim,
                                self.domains.get_mut_typed::<CircuitRt>().map(|r| &mut r.circuit),
                                wb_dt_th,
                                eff_need_outputs,
                            );
                            self.domains.put_typed(th);
                        }
                        self.mr.thermal_steps_taken += steps;
                        self.mr.thermal_dt_cur = h_cur;
                        if min_h > 0.0 {
                            self.mr.thermal_dt_min =
                                if self.mr.thermal_dt_min <= 0.0 { min_h } else { self.mr.thermal_dt_min.min(min_h) };
                        }
                        self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(max_h);
                        self.post_thermal_sync(wb_dt_th, eff_need_outputs, &mut step_event)?;
                        self.sim.domain_timers_mut().thermal += wb_th_secs + t_sc.elapsed().as_secs_f64();
                        thermal_done_in_wave_b = true;
                    }
                    WaveBThermalOut::Err(e) => return Err(e),
                }
            }
        } else {
            if strong {
                let chrono_before = self.sim.chrono_detail_timers().step;
                let t_str = std::time::Instant::now();
                self.cfd_coupled_step(t0, dt)?;
                let w_tot = t_str.elapsed().as_secs_f64();
                let chrono_part = (self.sim.chrono_detail_timers().step - chrono_before).clamp(0.0, w_tot);
                self.sim.domain_timers_mut().chrono += chrono_part;
                self.sim.domain_timers_mut().cfd += (w_tot - chrono_part).max(0.0);
            } else {
                self.chrono_step_with(dt, on_substep, vbd_pre_done)?;
            }
            if let Some((t_cfd1, dt_cfd)) = async_cfd_pending {
                self.finish_async_cfd(t_cfd1, dt_cfd)?;
            }
        }

        if !self.weld_fe.is_empty() {
            let t_now = self.sim.time();
            for w in &self.weld_fe {
                w.sample(&mut self.sim, t_now);
            }
        }
        if !self.mech_heat.is_empty() {
            let mut th = self.domains.take_typed::<ThermalRt>();
            crate::assemble::mech_heat_after(&mut self.mech_heat, &mut self.sim, th.as_deref_mut());
            if let Some(th) = th {
                self.domains.put_typed(th);
            }
        }
        self.push_vbd_heat_to_thermal();
        if !self.electro.is_empty() {
            for ep in &self.electro {
                if ep.has_mech_coupling() {
                    ep.sync_mech_post(&mut self.sim, t0 + dt)?;
                }
            }
        }

        if !thermal_done_in_wave_b
            && let Some(dt_th) = thermal_dt_run
            && let Some(mut th) = self.domains.take_typed::<ThermalRt>()
        {
            let t_dom = std::time::Instant::now();
            let th_res = (|| -> Result<(), String> {
                if self.substeps.use_adaptive_thermal() {
                    if self.mr.thermal_dt_cur <= 0.0 && thermal_dt > 0.0 && thermal_dt < dt_th {
                        self.mr.thermal_dt_cur = thermal_dt;
                    }
                    let (n_sub, min_h, max_h) = th.after_adaptive_ex(
                        &mut self.sim,
                        self.domains.get_mut_typed::<CircuitRt>().map(|r| &mut r.circuit),
                        t0 + dt,
                        dt_th,
                        dt_tol_cfg,
                        &mut self.mr.thermal_dt_cur,
                        eff_need_outputs,
                    )?;
                    self.mr.thermal_steps_taken += n_sub;
                    if min_h > 0.0 {
                        self.mr.thermal_dt_min =
                            if self.mr.thermal_dt_min <= 0.0 { min_h } else { self.mr.thermal_dt_min.min(min_h) };
                    }
                    self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(max_h);
                } else if thermal_sub {
                    let n = MultiRateSchedule::sub_count(dt, thermal_dt);
                    let dt_sub = dt_th / n as f64;
                    for k in 0..n {
                        let t_sub = t0 + (k + 1) as f64 * dt_sub;
                        let need_out = eff_need_outputs && k + 1 == n;
                        th.after_ex(
                            &mut self.sim,
                            self.domains.get_mut_typed::<CircuitRt>().map(|r| &mut r.circuit),
                            t_sub,
                            dt_sub,
                            need_out,
                        )?;
                    }
                    self.mr.thermal_steps_taken += n as u64;
                    self.mr.thermal_dt_cur = dt_sub;
                    self.mr.thermal_dt_min =
                        if self.mr.thermal_dt_min <= 0.0 { dt_sub } else { self.mr.thermal_dt_min.min(dt_sub) };
                    self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(dt_sub);
                } else {
                    th.after_ex(
                        &mut self.sim,
                        self.domains.get_mut_typed::<CircuitRt>().map(|r| &mut r.circuit),
                        t0 + dt,
                        dt_th,
                        eff_need_outputs,
                    )?;
                    self.mr.thermal_steps_taken += 1;
                    self.mr.thermal_dt_cur = dt_th;
                    self.mr.thermal_dt_min =
                        if self.mr.thermal_dt_min <= 0.0 { dt_th } else { self.mr.thermal_dt_min.min(dt_th) };
                    self.mr.thermal_dt_max = self.mr.thermal_dt_max.max(dt_th);
                }
                Ok(())
            })();
            self.domains.put_typed(th);
            let sync_res = if th_res.is_ok() {
                // the network pushed the temperatures of the end of the step into the circuit elements: refresh the
                // channels (temperatures, temperature-dependent resistances) so that they belong to the same instant
                self.post_thermal_sync(dt_th, eff_need_outputs, &mut step_event)
            } else {
                Ok(())
            };
            self.sim.domain_timers_mut().thermal += t_dom.elapsed().as_secs_f64();
            th_res?;
            sync_res?;
        } else if thermal_dt_run.is_none() && !self.electro.is_empty() {
            for ep in &self.electro {
                if ep.has_thermal_coupling() {
                    ep.pull_temperature(&mut self.sim, None)?;
                }
            }
        }

        // Track el_thermostat temperature margin T - T_hi / T - T_lo when adaptive thermal or AutoAdaptive is active.
        if (self.substeps.use_adaptive_thermal() || self.substeps.mode == crate::model::SteppingMode::AutoAdaptive)
            && self.domains.has(DomainId::Circuit)
        {
            let margin_now = self.thermostat_guard_margin();
            if let Some(rt) = self.circuit_mut() {
                rt.prev_thermostat_margin = rt.last_thermostat_margin;
                rt.last_thermostat_margin = margin_now;
                rt.last_thermostat_dt = dt;
            }
        }
        if self.domains.has(DomainId::Rom) {
            let t_dom = std::time::Instant::now();
            let r = self.domains.rom_after(&mut self.sim, dt);
            self.sim.domain_timers_mut().rom += t_dom.elapsed().as_secs_f64();
            r?;
        }
        self.record_cosim_energy(dt, thermal_dt_run, &motor_bonds, circ_th_pre, gas_mech_pre);
        // Sadjina (2017) power-bond energy residual monitor across CFD, thermal, and motor ports.
        if track_power_bond {
            let mut de_bond = 0.0_f64;
            let mut e_transfer = 0.0_f64;
            let mut e_motor_transfer = 0.0_f64;
            let mut e_other_bond = 0.0_f64;
            let mut e_motor_scale = 0.0_f64;
            let has_motor_bonds = !motor_bonds.is_empty();
            for &dom_id in DEFAULT_COSIM_SCHEDULE.power_bond_order {
                if dom_id == DomainId::Circuit {
                    for (l, w0, wb, t_avg) in std::mem::take(&mut motor_bonds) {
                        let w1 = self.link_state(&l)[1];
                        let w_mid = 0.5 * (w0 + w1);
                        let e_m = (t_avg * w_mid * dt).abs();
                        de_bond += (t_avg * (w_mid - wb) * dt).abs();
                        e_transfer += e_m;
                        e_motor_transfer += e_m;
                        // Characteristic zero-speed torque-energy floor |t_avg| * w_ref * dt (w_ref = 1 rad/s)
                        // so eps_E does not collapse to |w_mid - wb| / |w_mid| before peak speed is reached.
                        e_motor_scale += t_avg.abs() * dt;
                    }
                } else if dom_id == DomainId::Cfd && self.cfd_strong() {
                    // Strongly coupled CFD iterates FSI loads/kinematics to convergence; no ZOH lag.
                } else if let Some((de_d, es_d)) = self.domains.get(dom_id).and_then(|d| d.power_bond_terms(dt))
                    && de_d.is_finite()
                    && es_d.is_finite()
                {
                    de_bond += de_d.abs();
                    e_other_bond += de_d.abs();
                    e_transfer += es_d.abs();
                }
            }
            // Scope the dt-scaled peak motor power floor (p_peak * dt) strictly to motor-only
            // low-speed regimes so non-motor (CFD/thermal) power bonds are never desensitized and
            // step-size changes remain properly scaled.
            let e_motor_peak = if has_motor_bonds {
                self.cosim_energy.update_motor_power_floor(e_motor_transfer, dt)
            } else {
                0.0
            };
            let motor_only = has_motor_bonds && e_other_bond <= 1e-12;
            let e_motor_floor = e_motor_peak.max(e_motor_scale);
            let e_denom = if motor_only {
                e_transfer.max(e_motor_floor).max(1e-6)
            } else {
                e_transfer.max(1e-6)
            };
            let eps_e = if de_bond > 1e-12 || e_transfer > 1e-12 { de_bond / e_denom } else { 0.0 };
            if eps_e.is_finite() {
                self.mr.power_bond_last_eps = eps_e;
                self.mr.power_bond_max_eps = self.mr.power_bond_max_eps.max(eps_e);
                let (_dt_tol, _v_imp, tol_e) = self.substeps.accuracy_tols();
                let motor_has_kink = motor_only
                    && self.circuit().is_some_and(|rt| rt.motor_omega_hist.iter().any(|h| h.is_kink()));
                // Suppress ZOH order-drop solely from low-speed denominator collapse when the motor
                // speed history shows no kinematic kink and de_bond is negligible vs the dt-scaled
                // motor power/torque floor.
                let low_speed_motor_ok = motor_only
                    && !motor_has_kink
                    && e_transfer < 0.05 * e_motor_floor
                    && de_bond <= 5.0 * tol_e * e_motor_floor;
                if eps_e > tol_e && !low_speed_motor_ok {
                    step_event = true;
                    if eps_e > 5.0 * tol_e {
                        self.mr.power_bond_warn_count += 1;
                        if self.mr.power_bond_warn_count <= 5 {
                            let suffix = if self.mr.power_bond_warn_count == 5 {
                                " (further occurrences summarized at end of run)"
                            } else {
                                ""
                            };
                            self.log.push(format!(
                                "warning: power-bond residual eps_E = {eps_e:.3e} exceeds 5x tolerance ({:.3e}) at t = {:.4} s: dropping interface extrapolation to ZOH (consider reducing Study dt or tightening accuracy preset){suffix}",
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
        self.sim.end_whole_step(step_t0.elapsed().as_secs_f64(), dt);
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
    pub(crate) fn chrono_step_with<F>(&mut self, dt: f64, mut on_substep: F, vbd_pre_done: bool) -> Result<(), String>
    where
        F: FnMut(&mut Self, f64),
    {
        // Pure-0D clock bypass: zero real mechanical DOFs (no Chrono bodies/FE/shafts/VBD/sensors).
        // Advance the pure-Rust simulation clock directly without invoking Chrono `DoStepDynamics`,
        // preserving exact timestamps and multi-rate sub-step observer hooks.
        if self.sim.is_pure_clock() {
            let mech_dt = self.substeps.mech_dt;
            if MultiRateSchedule::is_substep(dt, mech_dt) {
                let n = MultiRateSchedule::sub_count(dt, mech_dt);
                let dt_sub = dt / n as f64;
                for k in 0..n {
                    self.sim.step(dt_sub)?;
                    self.mr.mech_steps_taken += 1;
                    self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt_sub);
                    self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt_sub);
                    if k + 1 < n {
                        let t_sub = self.sim.time();
                        on_substep(self, t_sub);
                    }
                }
            } else {
                self.sim.step(dt)?;
                self.mr.mech_steps_taken += 1;
                self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt);
                self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt);
            }
            return Ok(());
        }

        // Mechanical superstepping (`mech_dt > dt`, e.g. 2 kHz crank on a 50 kHz gas engine):
        // accumulate macro steps in `self.mr.mech_acc` until `mech_dt` is reached, then advance
        // Chrono once over the accumulated interval `dt_mech`.
        let dt = if self.mech_superstep_active(dt) {
            match MultiRateSchedule::plan(0.0, dt, self.substeps.mech_dt, &mut self.mr.mech_acc) {
                MultiRateSchedule::Skip => return Ok(()),
                MultiRateSchedule::Run { dt_sub, .. } => dt_sub,
            }
        } else {
            dt
        };

        // Fixed-cadence path: bit-identical for SteppingMode::Fixed and mandatory for TDPF hydrodynamics.
        let has_step_owner = self.domains.has_sim_step_owner();
        if !self.substeps.use_adaptive_mech() || has_step_owner {
            let mut mech_dt = self.substeps.mech_dt;
            // When explicitly-coupled tendons / mimic joints / hydroelastic contacts require a
            // smaller stability step (e.g. low inertia or high stiffness) and TDPF does not lock
            // the step size, substep automatically up to 64 substeps per macro step.
            if !has_step_owner
                && let Some(ex_dt) = self.domains.min_stable_mech_dt(DEFAULT_COSIM_SCHEDULE.chrono_substep_pre_order)
            {
                let ex_dt_capped = ex_dt.max(dt / 64.0);
                mech_dt = if mech_dt > 0.0 { mech_dt.min(ex_dt_capped) } else { ex_dt_capped };
            }
            // Step VBD once per macro step (unless already overlapped & collected before Wave B).
            if !vbd_pre_done {
                let has_vbd = self.domains.has(DomainId::Vbd);
                let t_pre = std::time::Instant::now();
                self.domains.run_mech_macro_pre(DEFAULT_COSIM_SCHEDULE.chrono_macro_pre_order, &mut self.sim, dt)?;
                if has_vbd {
                    self.sim.domain_timers_mut().vbd += t_pre.elapsed().as_secs_f64();
                }
            }
            let out_before = self.sim.domain_timers().output;
            let t_ch = std::time::Instant::now();
            if MultiRateSchedule::is_substep(dt, mech_dt) {
                let n = MultiRateSchedule::sub_count(dt, mech_dt);
                let dt_sub = dt / n as f64;
                for k in 0..n {
                    self.domains.run_mech_substep_and_step(
                        DEFAULT_COSIM_SCHEDULE.chrono_substep_pre_order,
                        &mut self.sim,
                        k,
                        dt_sub,
                    )?;
                    if let Some(th) = self.domains.get_mut_typed::<ThermalRt>() {
                        th.record_fe_substep(&mut self.sim, dt_sub);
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
                self.domains.run_mech_substep_and_step(
                    DEFAULT_COSIM_SCHEDULE.chrono_substep_pre_order,
                    &mut self.sim,
                    0,
                    dt,
                )?;
                self.mr.mech_steps_taken += 1;
                self.mr.mech_dt_min = self.mr.mech_dt_min.min(dt);
                self.mr.mech_dt_max = self.mr.mech_dt_max.max(dt);
            }
            self.domains.run_mech_macro_post(DEFAULT_COSIM_SCHEDULE.chrono_macro_post_order, &mut self.sim)?;
            let out_delta = self.sim.domain_timers().output - out_before;
            self.sim.domain_timers_mut().chrono += (t_ch.elapsed().as_secs_f64() - out_delta).max(0.0);
            return Ok(());
        }

        // Event-driven & activity-aware adaptive mechanics stepping (non-TDPF).
        if !(dt > 0.0 && dt.is_finite()) {
            return Ok(());
        }
        let dt_coarse = self.domains.clamp_adaptive_mech_dt(DEFAULT_COSIM_SCHEDULE.chrono_substep_pre_order, dt, dt);
        let dt_floor = 5e-4_f64.min(dt_coarse);
        let dt_fine = if self.substeps.mech_dt > 0.0 {
            self.substeps.mech_dt.clamp(1e-12_f64.min(dt_coarse), dt_coarse)
        } else {
            (dt_coarse * 0.2).clamp(dt_floor, dt_coarse)
        };
        let (_dt_tol_k, v_imp, _eps_e) = self.substeps.accuracy_tols();

        if !self.mr.mech_dt_cur.is_finite() || self.mr.mech_dt_cur <= 0.0 {
            self.sim.set_auto_jacobian(true);
            // Outer adaptive `mech_dt_cur` ladder already governs `h` and halves on Newton
            // non-convergence; keep Chrono's internal HHT step controller off so mid-step
            // subdivisions do not fight outer substeps or excite high-frequency ringing in stiff FE meshes.
            self.sim.set_step_control(false);
            self.mr.mech_dt_cur = snap_ladder_floor(dt_fine, dt_fine, dt_coarse);
        } else {
            self.mr.mech_dt_cur = snap_ladder_floor(self.mr.mech_dt_cur.clamp(dt_fine, dt_coarse), dt_fine, dt_coarse);
        }

        let can_hib = self.sim.can_hibernate_mech();
        let live_input_active = if can_hib
            && (!self.live_controls.is_empty() || !self.live_vehicles.is_empty() || self.mr.live_input_dirty_steps > 0)
        {
            let t_now = self.sim.time();
            self.poll_live_input_activity(t_now)
        } else {
            false
        };
        let has_active_external_load = self.domains.has_external_mech_load() || live_input_active;

        // Step VBD once per macro step before adaptive mechanics substepping (unless already
        // overlapped & collected before Wave B).
        if !vbd_pre_done {
            let has_vbd = self.domains.has(DomainId::Vbd);
            let t_pre = std::time::Instant::now();
            self.domains.run_mech_macro_pre(DEFAULT_COSIM_SCHEDULE.chrono_macro_pre_order, &mut self.sim, dt)?;
            if has_vbd {
                self.sim.domain_timers_mut().vbd += t_pre.elapsed().as_secs_f64();
            }
        }
        let out_before = self.sim.domain_timers().output;
        let t_ch = std::time::Instant::now();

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

            self.domains.run_mech_substep_pre(
                DEFAULT_COSIM_SCHEDULE.chrono_substep_pre_order,
                &mut self.sim,
                sub_iter - 1,
                h,
            )?;
            let term_before = self.sim.newton_terminated();
            self.sim.step(h)?;
            let term_after = self.sim.newton_terminated();
            if let Some(th) = self.domains.get_mut_typed::<ThermalRt>() {
                th.record_fe_substep(&mut self.sim, h);
            }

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

        self.domains.run_mech_macro_post(DEFAULT_COSIM_SCHEDULE.chrono_macro_post_order, &mut self.sim)?;
        let out_delta = self.sim.domain_timers().output - out_before;
        self.sim.domain_timers_mut().chrono += (t_ch.elapsed().as_secs_f64() - out_delta).max(0.0);
        Ok(())
    }

    /// Static study: DC operating point of the circuit coupled to the heat network (fixed point: Joule and Peltier
    /// heat of the operating point → steady temperatures → temperature-dependent resistances → operating point),
    /// then the static equilibrium of the Chrono system.
    pub fn do_static(&mut self, nonlinear: bool) -> Result<(), String> {
        self.domains.rom_prepare_static(&mut self.sim)?;
        self.static_fields()?;
        self.domains.rom_finish_static(&mut self.sim);
        if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
            push_electrodes(&mut self.sim, rt);
        }
        let wired_v_all: Vec<Vec<f64>> = self
            .electro
            .iter()
            .map(|ep| {
                self.domains
                    .get_typed::<CircuitRt>()
                    .map(|rt| rt.electro_wired_voltages(ep))
                    .unwrap_or_default()
            })
            .collect();
        let has_electro_th = self.electro.iter().any(|e| e.has_thermal_coupling());
        let need_electro_picard =
            self.electro.iter().any(|e| e.has_thermal_coupling() && (e.has_sigma_tc() || e.has_wired_electrodes()));
        for (ep, wv) in self.electro.iter().zip(&wired_v_all) {
            if ep.has_wired_electrodes() {
                ep.sync_static_conduction(&mut self.sim, wv)?;
            }
        }
        if need_electro_picard {
            let mut th = self.domains.take_typed::<ThermalRt>();
            for ep in &self.electro {
                if ep.has_thermal_coupling() {
                    ep.push_joule_heat(&mut self.sim, th.as_deref_mut());
                }
            }
            if let Some(t) = th {
                self.domains.put_typed(t);
            }
            if self.electro.iter().any(|e| e.has_wired_electrodes()) && self.domains.has(DomainId::Thermal) {
                self.static_fields()?;
                if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
                    push_electrodes(&mut self.sim, rt);
                }
                for ep in &self.electro {
                    if ep.has_wired_electrodes() {
                        let wv = self
                            .domains
                            .get_typed::<CircuitRt>()
                            .map(|rt| rt.electro_wired_voltages(ep))
                            .unwrap_or_default();
                        ep.sync_static_conduction(&mut self.sim, &wv)?;
                    }
                }
            }
        }
        if let Some(mut mag) = self.domains.take_typed::<MagRuntime>() {
            let r = if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
                mag.solve_static_with_circuit(&rt.circuit, &mut self.sim)
            } else {
                mag.solve_static_with_sim(0.0, &mut self.sim)
            };
            self.domains.put_typed(mag);
            r?;
        }
        if self.circuit().is_some_and(|rt| rt.pure) {
            return Ok(());
        }
        if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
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
        if self.thermal().is_some_and(|t| t.pure)
            || self.refrig().is_some_and(|r| r.pure)
            || self.hyd().is_some_and(|h| h.pure)
            || self.mag().is_some_and(|m| m.pure)
        {
            return Ok(());
        }
        let has_mag_fe_deform = self.domains.get_typed::<MagRuntime>().is_some_and(|m| m.has_fe_deformation());
        let has_electro_mech = self.electro.iter().any(|e| e.has_mech_coupling());
        if has_electro_mech {
            for ep in &self.electro {
                if ep.has_mech_coupling() {
                    ep.sync_mech_static(&mut self.sim, 0.0)?;
                }
            }
        }
        self.sim.do_static(nonlinear)?;
        if need_electro_picard {
            const MAX_ET_IT: usize = 30;
            const TOL_ET_T: f64 = 1e-6;
            const TOL_ET_P: f64 = 1e-7;
            let mut relax = 1.0_f64;
            let mut prev_dt = f64::INFINITY;
            let mut prev_p = vec![0.0_f64; self.electro.len()];
            let mut prev_wv: Vec<Vec<f64>> = self
                .electro
                .iter()
                .map(|ep| {
                    self.domains
                        .get_typed::<CircuitRt>()
                        .map(|rt| rt.electro_wired_voltages(ep))
                        .unwrap_or_default()
                })
                .collect();
            for _ in 0..MAX_ET_IT {
                let mut max_dt = 0.0_f64;
                for ep in &self.electro {
                    if ep.has_thermal_coupling() {
                        let th = self.domains.get_typed::<ThermalRt>();
                        max_dt = max_dt.max(ep.pull_temperature_relaxed(&mut self.sim, th, relax)?);
                    }
                }
                if max_dt > prev_dt * 0.95 && relax > 0.125 {
                    relax *= 0.5;
                }
                prev_dt = max_dt;
                let g_changed = self
                    .domains
                    .get_mut_typed::<CircuitRt>()
                    .is_some_and(|rt| rt.refresh_electro_conductances());
                let mut max_rel_dp = 0.0_f64;
                let mut max_dv = 0.0_f64;
                for (i, ep) in self.electro.iter().enumerate() {
                    let wv = self
                        .domains
                        .get_typed::<CircuitRt>()
                        .map(|rt| rt.electro_wired_voltages(ep))
                        .unwrap_or_default();
                    if ep.has_thermal_coupling() || ep.has_wired_electrodes() {
                        ep.sync_static_conduction(&mut self.sim, &wv)?;
                    }
                    if ep.has_thermal_coupling() {
                        let mut th = self.domains.take_typed::<ThermalRt>();
                        let p_new = ep.push_joule_heat(&mut self.sim, th.as_deref_mut());
                        if let Some(t) = th {
                            self.domains.put_typed(t);
                        }
                        max_rel_dp = max_rel_dp.max((p_new - prev_p[i]).abs() / p_new.abs().max(1e-12));
                        prev_p[i] = p_new;
                    }
                }
                if self.domains.has(DomainId::Thermal) || g_changed {
                    self.static_fields()?;
                    if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
                        push_electrodes(&mut self.sim, rt);
                    }
                    for (i, ep) in self.electro.iter().enumerate() {
                        let wv = self
                            .domains
                            .get_typed::<CircuitRt>()
                            .map(|rt| rt.electro_wired_voltages(ep))
                            .unwrap_or_default();
                        for (a, b) in wv.iter().zip(&prev_wv[i]) {
                            max_dv = max_dv.max((a - b).abs());
                        }
                        if wv.len() != prev_wv[i].len() {
                            max_dv = f64::INFINITY;
                        }
                        prev_wv[i] = wv.clone();
                        if ep.has_wired_electrodes() {
                            ep.sync_static_conduction(&mut self.sim, &wv)?;
                            if ep.has_thermal_coupling() {
                                let mut th = self.domains.take_typed::<ThermalRt>();
                                let p_new = ep.push_joule_heat(&mut self.sim, th.as_deref_mut());
                                if let Some(t) = th {
                                    self.domains.put_typed(t);
                                }
                                max_rel_dp = max_rel_dp.max((p_new - prev_p[i]).abs() / p_new.abs().max(1e-12));
                                prev_p[i] = p_new;
                            }
                        }
                    }
                }
                self.sim.do_static(nonlinear)?;
                for ep in &self.electro {
                    let wv = self
                        .domains
                        .get_typed::<CircuitRt>()
                        .map(|rt| rt.electro_wired_voltages(ep))
                        .unwrap_or_default();
                    if ep.has_thermal_coupling() || ep.has_wired_electrodes() {
                        ep.sync_static_conduction(&mut self.sim, &wv)?;
                    }
                }
                if max_dt <= TOL_ET_T && max_rel_dp <= TOL_ET_P && max_dv <= 1e-8 {
                    break;
                }
            }
            for ep in &self.electro {
                if ep.has_thermal_coupling() {
                    let th = self.domains.get_typed::<ThermalRt>();
                    ep.pull_temperature(&mut self.sim, th)?;
                }
                let wv = self
                    .domains
                    .get_typed::<CircuitRt>()
                    .map(|rt| rt.electro_wired_voltages(ep))
                    .unwrap_or_default();
                if ep.has_thermal_coupling() || ep.has_wired_electrodes() {
                    ep.sync_static_conduction(&mut self.sim, &wv)?;
                }
            }
        } else if has_electro_th {
            for ep in &self.electro {
                if ep.has_thermal_coupling() {
                    let th = self.domains.get_typed::<ThermalRt>();
                    ep.pull_temperature(&mut self.sim, th)?;
                }
            }
        }
        if has_mag_fe_deform || has_electro_mech {
            let tol = 1e-10 * self.size.max(1e-6);
            let n_nodes = self.sim.node_count();
            for _ in 0..24 {
                let prev_pts = self.sim.nodes_pos(0, n_nodes);
                let mut max_du = 0.0_f64;
                for ep in &self.electro {
                    if ep.has_mech_coupling() {
                        max_du = max_du.max(ep.sync_mech_static(&mut self.sim, 0.0)?);
                    }
                }
                if let Some(mut mag) = self.domains.take_typed::<MagRuntime>() {
                    let r = if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
                        mag.solve_static_with_circuit(&rt.circuit, &mut self.sim)
                    } else {
                        mag.solve_static_with_sim(0.0, &mut self.sim)
                    };
                    self.domains.put_typed(mag);
                    r?;
                }
                self.sim.do_static(nonlinear)?;
                let cur_pts = self.sim.nodes_pos(0, n_nodes);
                for (a, b) in prev_pts.iter().zip(&cur_pts) {
                    max_du = max_du.max((a - b).abs());
                }
                if max_du <= tol {
                    break;
                }
            }
            for ep in &self.electro {
                if ep.has_mech_coupling() {
                    ep.sync_mech_static(&mut self.sim, 0.0)?;
                }
            }
            if let Some(mut mag) = self.domains.take_typed::<MagRuntime>() {
                let r = if let Some(rt) = self.domains.get_typed::<CircuitRt>() {
                    mag.solve_static_with_circuit(&rt.circuit, &mut self.sim)
                } else {
                    mag.solve_static_with_sim(0.0, &mut self.sim)
                };
                self.domains.put_typed(mag);
                r?;
            }
        }
        Ok(())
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
        if let Some(rt) = self.circuit_mut() {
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
        let coupled = self.circuit().is_some_and(|rt| {
            self.domains.has(DomainId::Thermal)
                || self.domains.has(DomainId::Refrig)
                || self.domains.has(DomainId::Hyd)
                || rt.circuit.elems.iter().any(|e| {
                    eng::heat_of(&e.kind).is_some()
                        || matches!(
                            &e.kind,
                            Kind::Sw(s) if s.spec.kind != SwitchKind::Ideal && !s.ext_case && (s.spec.thermal.r_jc > 0.0 || s.spec.thermal.r_ca > 0.0)
                        )
                })
        });
        if !self.domains.has(DomainId::Circuit) || !coupled {
            if let Some(rt) = self.circuit_mut() {
                rt.circuit.dc_op()?;
            }
            // the liquid lines iterate with the thermal network themselves (hydraulics, then wall temperatures)
            let mut thermal_done = false;
            if let Some(mut h) = self.domains.take_typed::<HydRt>() {
                let r = h.steady(&mut self.sim, self.domains.get_mut_typed::<ThermalRt>());
                self.domains.put_typed(h);
                r?;
                thermal_done = true;
            }
            if let Some(mut r) = self.domains.take_typed::<RefRt>() {
                let res = r.steady(&mut self.sim, self.domains.get_mut_typed::<ThermalRt>());
                self.domains.put_typed(r);
                res?;
            } else if let (false, Some(th)) = (thermal_done, self.thermal_mut()) {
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
        let Some(mut rt) = self.domains.take_typed::<CircuitRt>() else { return Ok(()) };
        let loop_res = (|| -> Result<(), String> {
            for (i, e) in rt.circuit.elems.iter_mut().enumerate() {
                if let Some(y) = eng::heat_mut(&mut e.kind).and_then(|h| h.hyst.as_mut()) {
                    live_before.push((i, y.live));
                    y.live = true;
                }
            }
            for _ in 0..MAX_IT {
                let before: Vec<Option<[f64; 2]>> = rt.circuit.elems.iter().map(|e| temps_of(&e.kind)).collect();
                rt.circuit.dc_op()?;
                let dv = if x_prev.len() == rt.circuit.x.len() {
                    let scale = 1.0 + rt.circuit.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    rt.circuit.x.iter().zip(&x_prev).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / scale
                } else {
                    f64::INFINITY
                };
                x_prev = rt.circuit.x.clone();
                static_self_heat(&mut rt.circuit);
                if let Some(mut th) = self.domains.take_typed::<ThermalRt>() {
                    // heat of the operating point into the network, steady temperatures back into the elements; with
                    // refrigerant loops the loops are solved with the network in between
                    let tr = (|| -> Result<(), String> {
                        th.steady_coupled(&mut rt.circuit, &eng::dc_heat)?;
                        if let Some(r) = self.domains.get_mut_typed::<RefRt>() {
                            r.steady(&mut self.sim, Some(&mut *th))?;
                            th.steady_coupled(&mut rt.circuit, &eng::dc_heat)?;
                        }
                        if let Some(h) = self.domains.get_mut_typed::<HydRt>() {
                            h.steady(&mut self.sim, Some(&mut *th))?;
                            th.steady_coupled(&mut rt.circuit, &eng::dc_heat)?;
                        }
                        Ok(())
                    })();
                    self.domains.put_typed(th);
                    tr?;
                } else if let Some(r) = self.domains.get_mut_typed::<RefRt>() {
                    r.steady(&mut self.sim, None)?;
                } else if let Some(h) = self.domains.get_mut_typed::<HydRt>() {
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
            Ok(())
        })();
        self.domains.put_typed(rt);
        loop_res?;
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
            MultiRateSchedule::Run { t_start, dt_sub, n, is_coarse } => {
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
            MultiRateSchedule::Run { t_start, dt_sub, n, is_coarse } => {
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
        assert_eq!(s_eq, MultiRateSchedule::Run { t_start: 0.5, dt_sub: 0.01, n: 1, is_coarse: false });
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
        assert_eq!(s0, MultiRateSchedule::Run { t_start: 0.0, dt_sub: 0.01, n: 1, is_coarse: true });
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
            MultiRateSchedule::Run { t_start, dt_sub, n, is_coarse } => {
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

        let (seq_y, seq_outs, seq_stats) = crate::run::with_thread_budget(Some(1), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open seq");
            let outs: Vec<String> = cs.outputs().iter().map(|o| o.name.clone()).collect();
            cs.step_n(5).expect("step seq");
            (cs.sample(), outs, cs.wave_stats())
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
            let name = seq_outs.get(i).map(String::as_str).unwrap_or("");
            if name.starts_with("Solver | wall time") || name.starts_with("Solver | real-time factor") {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "channel {i} ({name}) diverged between sequential ({a}) and Wave B parallel ({b})"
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

        let (seq_y, seq_outs, seq_stats) = crate::run::with_thread_budget(Some(1), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open seq");
            let outs: Vec<String> = cs.outputs().iter().map(|o| o.name.clone()).collect();
            cs.step_n(5).expect("step seq");
            (cs.sample(), outs, cs.wave_stats())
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
            let name = seq_outs.get(i).map(String::as_str).unwrap_or("");
            if name.starts_with("Solver | wall time") || name.starts_with("Solver | real-time factor") {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "channel {i} ({name}) diverged between sequential ({a}) and Wave A parallel ({b})"
            );
        }
    }

    #[test]
    fn wave_b_parallel_electro_thermal_is_bit_identical_to_sequential() {
        use crate::model::{FnSpec, Project, StudyKind, Value};

        // Coupled electro-thermal + Chrono body model (`!th.attach.is_empty()`):
        // Wave B must overlap `thermal.solve_isolated || chrono_step_with` when budget >= 2
        // and produce bit-identical channel outputs to sequential execution.
        let mut p = Project::default();
        p.name = "WaveBElectroThermalBitExact".into();
        p.study.kind = StudyKind::Transient;
        p.study.dt = 1e-2;
        p.study.t_end = 0.05;
        p.study.threads = 1;

        let body = p.add("body", [0.0, 0.0]);
        p.set(body, "mass", Value::Num(2.0));

        let vsrc = p.add("el_vsource", [0.0, 200.0]);
        p.set(vsrc, "dc", Value::Num(10.0));
        let res = p.add("el_resistor", [150.0, 200.0]);
        p.set(res, "r", Value::Num(10.0));
        let gnd = p.add("el_ground", [150.0, 320.0]);
        assert!(p.connect((vsrc, "p"), (res, "p")));
        assert!(p.connect((res, "n"), (gnd, "p")));
        assert!(p.connect((vsrc, "n"), (gnd, "p")));

        let mass = p.add("th_mass", [350.0, 200.0]);
        p.set(mass, "c", Value::Num(20.0));
        p.set(mass, "T0", Value::Num(300.0));
        let cond = p.add("th_conduction", [500.0, 200.0]);
        p.set(cond, "r", Value::Num(1.0));
        let amb = p.add("th_temperature", [650.0, 200.0]);
        p.set(amb, "T", Value::Func(FnSpec::Const { v: 293.15 }));
        assert!(p.connect((res, "heat"), (mass, "node")));
        assert!(p.connect((mass, "node"), (cond, "a")));
        assert!(p.connect((cond, "b"), (amb, "node")));

        let (seq_y, seq_outs, seq_stats) = crate::run::with_thread_budget(Some(1), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open seq");
            let outs: Vec<String> = cs.outputs().iter().map(|o| o.name.clone()).collect();
            cs.step_n(5).expect("step seq");
            (cs.sample(), outs, cs.wave_stats())
        });
        let (par_y, par_stats) = crate::run::with_thread_budget(Some(2), || {
            let mut cs = CoSim::open_with_threads(&p, 0, Some(1)).expect("open par");
            cs.step_n(5).expect("step par");
            (cs.sample(), cs.wave_stats())
        });

        assert_eq!(seq_stats.wave_b_overlaps, 0);
        assert_eq!(par_stats.wave_b_overlaps, 5);
        assert_eq!(par_stats.wave_b_jacobi_circuit, 0, "Regular study must never enable RT Jacobi circuit");
        assert_eq!(seq_y.len(), par_y.len());
        for (i, (&a, &b)) in seq_y.iter().zip(&par_y).enumerate() {
            let name = seq_outs.get(i).map(String::as_str).unwrap_or("");
            if name.starts_with("Solver | wall time") || name.starts_with("Solver | real-time factor") {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "channel {i} ({name}) diverged between sequential ({a}) and Wave B electro-thermal ({b})"
            );
        }
    }

    #[test]
    fn rt_jacobi_circuit_and_particle_steps_gating() {
        use crate::model::PhysicsSteps;

        let def = PhysicsSteps::default();
        assert!(def.is_default());
        assert!(!def.rt_jacobi_circuit);
        assert_eq!(def.sph_dt, 0.0);
        assert_eq!(def.mpm_dt, 0.0);

        let rt_both = PhysicsSteps::rt_fast_profile(1e-4, true, false, true, true, true)
            .with_rt_particle_cadences(1e-4, true, true, true);
        assert!(rt_both.rt_jacobi_circuit);
        assert!(rt_both.sph_dt > 0.0);
        assert!(rt_both.mpm_dt > 0.0);
        assert!(!rt_both.is_default());
        assert!(rt_both.any_active());

        let rt_no_mech = PhysicsSteps::rt_fast_profile(1e-3, false, false, false, false, true);
        assert!(!rt_no_mech.rt_jacobi_circuit);
    }

    #[test]
    fn step_n_defers_outputs_and_preserves_closed_loop_control_bit_exact() {
        use crate::model::{FnSpec, Project, StudyKind, Value};

        // Case 1: Electro-thermal plant without controllers (intermediate step_n sub-repeats defer outputs).
        let mut p_open = Project::default();
        p_open.name = "StepNOpenLoopBitExact".into();
        p_open.study.kind = StudyKind::Transient;
        p_open.study.dt = 1e-2;
        p_open.study.t_end = 0.08;
        p_open.study.threads = 1;

        let vsrc = p_open.add("el_vsource", [0.0, 0.0]);
        p_open.set(vsrc, "dc", Value::Num(12.0));
        let res = p_open.add("el_resistor", [150.0, 0.0]);
        p_open.set(res, "r", Value::Num(10.0));
        let gnd = p_open.add("el_ground", [150.0, 120.0]);
        assert!(p_open.connect((vsrc, "p"), (res, "p")));
        assert!(p_open.connect((res, "n"), (gnd, "p")));
        assert!(p_open.connect((vsrc, "n"), (gnd, "p")));

        let mass = p_open.add("th_mass", [350.0, 0.0]);
        p_open.set(mass, "c", Value::Num(20.0));
        p_open.set(mass, "T0", Value::Num(300.0));
        let cond = p_open.add("th_conduction", [500.0, 0.0]);
        p_open.set(cond, "r", Value::Num(1.0));
        let amb = p_open.add("th_temperature", [650.0, 0.0]);
        p_open.set(amb, "T", Value::Func(FnSpec::Const { v: 293.15 }));
        assert!(p_open.connect((res, "heat"), (mass, "node")));
        assert!(p_open.connect((mass, "node"), (cond, "a")));
        assert!(p_open.connect((cond, "b"), (amb, "node")));

        // Case 2: Closed-loop PID thermal plant (controller samples probes every step).
        let mut p_ctl = Project::default();
        p_ctl.name = "StepNClosedLoopPidBitExact".into();
        p_ctl.study.kind = StudyKind::Transient;
        p_ctl.study.dt = 2e-2;
        p_ctl.study.t_end = 0.2;
        p_ctl.study.threads = 1;

        let m = p_ctl.add("th_mass", [0.0, 0.0]);
        p_ctl.components.iter_mut().find(|c| c.id == m).unwrap().name = "Mass".into();
        p_ctl.set(m, "c", Value::Num(1000.0));
        p_ctl.set(m, "T0", Value::Num(293.15));

        let cv = p_ctl.add("th_convection", [150.0, 0.0]);
        p_ctl.set(cv, "h", Value::Num(10.0));
        p_ctl.set(cv, "area", Value::Num(1.0));
        p_ctl.set(cv, "Tf", Value::Func(FnSpec::Const { v: 293.15 }));

        let q = p_ctl.add("th_heat_source", [-150.0, 0.0]);
        p_ctl.components.iter_mut().find(|c| c.id == q).unwrap().name = "Heater".into();
        p_ctl.set(q, "P", Value::Func(FnSpec::Const { v: 0.0 }));

        let pid = p_ctl.add("ctl_pid", [-150.0, -120.0]);
        p_ctl.set(pid, "meas", Value::Text("Mass | temperature".into()));
        p_ctl.set(pid, "sp", Value::Func(FnSpec::Const { v: 313.15 }));
        p_ctl.set(pid, "target", Value::Text("Heater | P".into()));
        p_ctl.set(pid, "kp", Value::Num(40.0));
        p_ctl.set(pid, "ki", Value::Num(4.0));
        p_ctl.set(pid, "u_min", Value::Num(-5000.0));
        p_ctl.set(pid, "u_max", Value::Num(5000.0));

        assert!(p_ctl.connect((cv, "surface"), (m, "node")));
        assert!(p_ctl.connect((q, "node"), (m, "node")));

        for (label, proj) in [("open_loop", &p_open), ("closed_loop_pid", &p_ctl)] {
            let (y_single, y_batch, outs) = crate::run::with_thread_budget(Some(1), || {
                let mut cs1 = CoSim::open_with_threads(proj, 0, Some(1)).expect("open single");
                let outs: Vec<String> = cs1.outputs().iter().map(|o| o.name.clone()).collect();
                for _ in 0..8 {
                    cs1.step().expect("step");
                }
                let y1 = cs1.sample();

                let mut cs2 = CoSim::open_with_threads(proj, 0, Some(1)).expect("open batch");
                cs2.step_n(8).expect("step_n");
                let y2 = cs2.sample();
                (y1, y2, outs)
            });

            assert_eq!(y_single.len(), y_batch.len(), "{label}: output length mismatch");
            for (i, (&a, &b)) in y_single.iter().zip(&y_batch).enumerate() {
                let name = outs.get(i).map(String::as_str).unwrap_or("");
                if name.starts_with("Solver | wall time") || name.starts_with("Solver | real-time factor") {
                    continue;
                }
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: channel {i} ({name}) diverged between 8x step() ({a}) and step_n(8) ({b})"
                );
            }
        }
    }
}

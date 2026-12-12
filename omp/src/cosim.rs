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
use crate::model::{Project, StudyKind, Value};
use crate::realtime::{ControlTarget, LiveControl};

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

fn eval_probe_direct(sim: &mut crate::chrono::Sim, cache: &mut EvalCache, dom: &DomainOuts<'_>, p: &Probe) -> f64 {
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
        self.b.step(self.dt)?;
        self.steps += 1;
        Ok(())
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

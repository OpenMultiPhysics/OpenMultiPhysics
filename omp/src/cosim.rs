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
//! The assembly is done once per [`CoSim`]; [`CoSim::reset`] assembles again.

use crate::assemble::{self, Built};
use crate::model::{Project, StudyKind};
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
}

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
        let proj = resolved_project(&project.rooted(), case)?;
        if proj.study.kind != StudyKind::Transient {
            return Err(format!("stepped simulation needs a Transient study (the study is '{}')", proj.study.kind.name()));
        }
        let (b, dt) = Self::build(&proj, case)?;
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
        Ok(CoSim { project: proj, case, b, dt, inputs, outputs, targets, u, touched: vec![false; n], applied: vec![None; n], steps: 0 })
    }

    /// Assembly, study settings, initialization and the controller sample at t = 0 (as the real-time worker does).
    fn build(proj: &Project, case: usize) -> Result<(Built, f64), String> {
        let issues = crate::validate::validate(proj);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(proj)).collect();
        if !errors.is_empty() {
            return Err(format!("the model is not valid:\n  - {}", errors.join("\n  - ")));
        }
        let mut b = assemble::assemble_interactive(proj, case)?;
        crate::control::label_units(&mut b, proj);
        crate::run::apply_study_settings(&mut b, proj, None, &mut |_| {});
        b.sim.initialize()?;
        let dt = proj.study.dt.max(crate::scope::min_dt_for(proj));
        crate::control::sample(&mut b, 0.0)?;
        Ok((b, dt))
    }

    /// Assembles the model again: time 0, initial state, inputs back at their initial values.
    pub fn reset(&mut self) -> Result<(), String> {
        let (b, dt) = Self::build(&self.project, self.case)?;
        self.b = b;
        self.dt = dt;
        self.u = self.inputs.iter().map(|i| i.initial).collect();
        self.touched = vec![false; self.u.len()];
        self.applied = vec![None; self.u.len()];
        self.steps = 0;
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

    /// `step(u) -> y`: sets all inputs, takes one study step and returns all outputs.
    pub fn step_with(&mut self, u: &[f64]) -> Result<Vec<f64>, String> {
        self.set_inputs(u)?;
        self.step()?;
        Ok(self.sample())
    }

    /// Log lines the model produced while running (warnings of the solvers).
    pub fn take_log(&mut self) -> Vec<String> {
        std::mem::take(&mut self.b.log)
    }
}

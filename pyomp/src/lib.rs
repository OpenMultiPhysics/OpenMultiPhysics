//! `pyomp._native`: the PyO3 extension module of the OpenMultiPhysics Python SDK.
//!
//! The extension is deliberately small and string / bytes based: the Python package (`pyomp/python/pyomp`) turns JSON into
//! dictionaries and the raw `float64` buffers into NumPy arrays. All behaviour comes from the library crate `omp`:
//!
//! * [`Session`]: one open model with its last results, edited and run through the same tool layer the AI assistant and the
//!   MCP server use (`omp::mcp::tools::call_tool`): `new_model`, `open_model`, `add_component`, `set_params`, `connect`,
//!   `set_study`, `set_case_param`, `add_case`, `run_study`, `validate_model`, `save_model`, ... (`tool_names`). Results are read
//!   back as metadata (JSON) and as a `float64` buffer per case.
//! * [`Stepper`]: `step(u) -> y` on `omp::cosim::CoSim`, the headless counterpart of the real-time mode, for reinforcement
//!   learning loops, co-simulation and hardware-in-the-loop style drivers.
//!
//! Long calls (`run_study`, `Stepper` construction) keep the GIL: run them in a worker thread or process when other Python
//! threads must stay responsive. A [`Stepper`] must stay on the thread that made it (Chrono systems are not thread-safe).

use omp::cosim::CoSim;
use omp::mcp::tools::{self, Access, Local};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Value as Json, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn rt_err(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One open model and its results (the in-memory session of the headless MCP server).
#[pyclass(unsendable)]
struct Session {
    local: Local,
    cancel: Arc<AtomicBool>,
}

#[pymethods]
impl Session {
    #[new]
    fn new() -> Self {
        Session { local: Local::new(), cancel: Arc::new(AtomicBool::new(false)) }
    }

    /// Runs a tool of the tool layer: `args_json` is a JSON object; returns the tool's text result.
    fn call(&self, tool: &str, args_json: &str) -> PyResult<String> {
        let args: Json = if args_json.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(args_json).map_err(|e| PyValueError::new_err(format!("arguments are not valid JSON: {e}")))?
        };
        self.cancel.store(false, Ordering::Relaxed);
        tools::call_tool(&self.local, tool, &args, &self.cancel).map_err(rt_err)
    }

    /// Stops a running `run_study` (from another thread).
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Names of all tools.
    fn tool_names(&self) -> Vec<String> {
        tools::tool_defs().iter().map(|d| d.name.to_string()).collect()
    }

    /// Description and JSON schema of a tool (`{"name", "description", "effect", "schema"}`), or `None`.
    fn tool_info(&self, name: &str) -> Option<String> {
        tools::tool_def(name).map(|d| json!({"name": d.name, "description": d.description, "effect": format!("{:?}", d.effect), "schema": d.schema}).to_string())
    }

    /// The open model as JSON (the content of a `.omp.json` model file).
    fn project_json(&self) -> PyResult<String> {
        let v = self
            .local
            .edit("pyomp project", Box::new(|c| serde_json::to_value(&*omp::subassembly::rooted(c.project)).map_err(|e| e.to_string())))
            .map_err(rt_err)?;
        Ok(v.to_string())
    }

    /// Replaces the open model with the model JSON `text` (older model formats are migrated).
    fn load_project_json(&self, text: &str) -> PyResult<()> {
        let mut p: omp::model::Project = serde_json::from_str(text).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
        omp::migrate::migrate(&mut p);
        self.local
            .edit(
                "pyomp load",
                Box::new(move |c| {
                    *c.project = p;
                    c.results.clear();
                    c.results_changed = true;
                    c.replaced = true;
                    Ok(Json::Null)
                }),
            )
            .map(|_| ())
            .map_err(rt_err)
    }

    /// Metadata of the results of the last run: a JSON list with one entry per case (`case`, `case_name`, `kind`, `error`,
    /// `n_time`, `channels` (`comp`, `name`, `unit`), `metrics`).
    fn results_meta(&self) -> PyResult<String> {
        let v = self
            .local
            .edit(
                "pyomp results_meta",
                Box::new(|c| {
                    let list: Vec<Json> = c
                        .results
                        .iter()
                        .map(|r| {
                            json!({
                                "case": r.case,
                                "case_name": r.case_name,
                                "kind": r.kind.name(),
                                "error": r.error,
                                "wall_time": r.wall_time,
                                "n_time": r.time.len(),
                                "channels": r.channels.iter().map(|m| json!({"comp": m.comp, "name": m.name, "unit": m.unit})).collect::<Vec<_>>(),
                                "metrics": r.metrics.iter().map(|(a, b, v, u)| json!({"comp": a, "name": b, "value": v, "unit": u})).collect::<Vec<_>>(),
                            })
                        })
                        .collect();
                    Ok(Json::Array(list))
                }),
            )
            .map_err(rt_err)?;
        Ok(v.to_string())
    }

    /// Time histories of one case as little-endian `float64`: `[n_time, n_channels, time[n_time], channel 0[n_time], channel 1[n_time], ...]`
    /// (channels in the order of `results_meta`; missing samples are NaN).
    fn results_data<'py>(&self, py: Python<'py>, case: usize) -> PyResult<Bound<'py, PyBytes>> {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let b2 = buf.clone();
        self.local
            .edit(
                "pyomp results_data",
                Box::new(move |c| {
                    let r = c.results.iter().find(|r| r.case == case).ok_or_else(|| format!("no results for case {case}; run the study first"))?;
                    let (nt, nc) = (r.time.len(), r.channels.len());
                    let mut out: Vec<f64> = Vec::with_capacity(2 + nt * (nc + 1));
                    out.push(nt as f64);
                    out.push(nc as f64);
                    out.extend_from_slice(&r.time);
                    for k in 0..nc {
                        let d = r.data.get(k);
                        for j in 0..nt {
                            out.push(d.and_then(|d| d.get(j)).copied().unwrap_or(f64::NAN));
                        }
                    }
                    *b2.lock().unwrap_or_else(|e| e.into_inner()) = f64_bytes(&out);
                    Ok(Json::Null)
                }),
            )
            .map_err(rt_err)?;
        let bytes = buf.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Ok(PyBytes::new(py, &bytes))
    }

    /// Writes the model and all results to `path` as compressed HDF5 (`.ompr`, `.h5`, `.vtkhdf`; opens in the app and in ParaView).
    fn save_results(&self, path: &str) -> PyResult<()> {
        let path = PathBuf::from(path);
        self.local
            .edit(
                "pyomp save_results",
                Box::new(move |c| {
                    if c.results.is_empty() {
                        return Err("no results to save; run the study first".into());
                    }
                    omp::run::save_file_full(&path, &*c.project, Some(c.results.as_slice()), None, None)?;
                    Ok(Json::Null)
                }),
            )
            .map(|_| ())
            .map_err(rt_err)
    }

    /// Exports the spatial and time-series fields of one case as a ParaView VTKHDF file.
    fn export_vtkhdf(&self, case: usize, path: &str) -> PyResult<String> {
        let path = PathBuf::from(path);
        let v = self
            .local
            .edit(
                "pyomp export_vtkhdf",
                Box::new(move |c| {
                    let r = c.results.iter().find(|r| r.case == case).ok_or_else(|| format!("no results for case {case}; run the study first"))?;
                    let s = omp::export::export_vtkhdf(&path, r, &omp::export::VtkOptions::default())?;
                    Ok(Json::String(format!("{} ({} bytes, {} records) {}", s.path.display(), s.bytes, s.records, s.note)))
                }),
            )
            .map_err(rt_err)?;
        Ok(v.as_str().unwrap_or("").to_string())
    }
}

/// `step(u) -> y` on a model: see `omp::cosim::CoSim`.
#[pyclass(unsendable)]
struct Stepper {
    sim: CoSim,
}

#[pymethods]
impl Stepper {
    /// Assembles `case` of the model JSON (a Transient study) for stepping.
    #[new]
    #[pyo3(signature = (project_json, case=0))]
    fn new(project_json: &str, case: usize) -> PyResult<Self> {
        let mut p: omp::model::Project = serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
        omp::migrate::migrate(&mut p);
        let sim = CoSim::open(&p, case).map_err(rt_err)?;
        Ok(Stepper { sim })
    }

    /// Inputs (live controls) as JSON: `[{"name", "unit", "min", "max", "initial"}]`.
    fn inputs(&self) -> String {
        Json::Array(self.sim.inputs().iter().map(|i| json!({"name": i.name, "comp": i.comp, "label": i.label, "unit": i.unit, "min": i.min, "max": i.max, "initial": i.initial})).collect()).to_string()
    }

    /// Outputs (result channels) as JSON: `[{"name", "unit"}]`.
    fn outputs(&self) -> String {
        Json::Array(self.sim.outputs().iter().map(|o| json!({"name": o.name, "comp": o.comp, "channel": o.channel, "unit": o.unit})).collect()).to_string()
    }

    /// Study step [s] taken by `step`.
    fn dt(&self) -> f64 {
        self.sim.dt()
    }

    /// End time of the study [s].
    fn t_end(&self) -> f64 {
        self.sim.t_end()
    }

    /// Simulation time [s].
    fn time(&mut self) -> f64 {
        self.sim.time()
    }

    /// Steps taken since the assembly or the last reset.
    fn steps(&self) -> u64 {
        self.sim.steps()
    }

    fn set_input(&mut self, index: usize, value: f64) -> PyResult<()> {
        self.sim.set_input(index, value).map_err(rt_err)
    }

    fn set_inputs(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.sim.set_inputs(&values).map_err(rt_err)
    }

    /// One study step with the held inputs.
    fn step(&mut self) -> PyResult<()> {
        self.sim.step().map_err(rt_err)
    }

    /// Advances by `h` seconds (a multiple of the study step); returns the number of steps.
    fn advance(&mut self, h: f64) -> PyResult<usize> {
        self.sim.advance(h).map_err(rt_err)
    }

    /// All outputs now, little-endian `float64`.
    fn sample<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &f64_bytes(&self.sim.sample())))
    }

    /// `step(u) -> y`: sets all inputs, takes one step, returns all outputs (little-endian `float64`).
    fn step_with<'py>(&mut self, py: Python<'py>, u: Vec<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let y = self.sim.step_with(&u).map_err(rt_err)?;
        Ok(PyBytes::new(py, &f64_bytes(&y)))
    }

    /// Assembles the model again (time 0, initial state).
    fn reset(&mut self) -> PyResult<()> {
        self.sim.reset().map_err(rt_err)
    }

    /// Log lines of the solvers since the last call.
    fn take_log(&mut self) -> Vec<String> {
        self.sim.take_log()
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Session>()?;
    m.add_class::<Stepper>()?;
    m.add("__version__", omp::VERSION)?;
    Ok(())
}

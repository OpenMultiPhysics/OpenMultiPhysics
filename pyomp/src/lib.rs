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
//! * [`NativeVecEnv`]: `N` independent `CoSim` instances stepped in parallel across CPU cores via Rayon with the Python
//!   GIL released, backed by fast in-place `t = 0` resets.
//!
//! Long native calls (`Session::call`, `Session::save_results`, `Session::export_vtkhdf`, `Stepper::new`, `Stepper::step`,
//! `Stepper::step_n`, `Stepper::step_with`, `Stepper::step_selected`, `Stepper::advance`, `Stepper::reset*`, and
//! `NativeVecEnv` construction/stepping/reset) release the Python GIL (`py.allow_threads`) while accessing solver state
//! strictly under exclusive `Mutex` locks so no two threads ever access the same Chrono system concurrently.

use omp::cosim::CoSim;
use omp::mcp::tools::{self, Access, Local};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use serde_json::{Value as Json, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

const MAX_VEC_ENVS: usize = 256;

fn rt_err(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for x in values {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for x in values {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn lidar_f32_bytes(points: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(points.len() * 16);
    for p in points {
        for x in p {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

fn inputs_json_of(sim: &CoSim) -> String {
    Json::Array(
        sim.inputs()
            .iter()
            .map(|i| json!({"name": i.name, "comp": i.comp, "label": i.label, "unit": i.unit, "min": i.min, "max": i.max, "initial": i.initial}))
            .collect(),
    )
    .to_string()
}

fn outputs_json_of(sim: &CoSim) -> String {
    Json::Array(sim.outputs().iter().map(|o| json!({"name": o.name, "comp": o.comp, "channel": o.channel, "unit": o.unit})).collect()).to_string()
}

/// One open model and its results (the in-memory session of the headless MCP server).
///
/// Thread-safe (`Local` guards state with a `Mutex`; `cancel` is an `AtomicBool`), so `call("run_study", ...)`
/// releases the Python GIL and another thread can call `cancel()`.
#[pyclass]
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
    /// Releases the Python GIL while executing (including `run_study`).
    fn call(&self, py: Python<'_>, tool: &str, args_json: &str) -> PyResult<String> {
        let args: Json = if args_json.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(args_json).map_err(|e| PyValueError::new_err(format!("arguments are not valid JSON: {e}")))?
        };
        self.cancel.store(false, Ordering::Relaxed);
        let local = &self.local;
        let cancel = &self.cancel;
        py.allow_threads(|| tools::call_tool(local, tool, &args, cancel)).map_err(rt_err)
    }

    /// Stops a running `run_study` (safe to call from another Python thread).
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
    fn save_results(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path = PathBuf::from(path);
        let local = &self.local;
        py.allow_threads(|| {
            local.edit(
                "pyomp save_results",
                Box::new(move |c| {
                    if c.results.is_empty() {
                        return Err("no results to save; run the study first".into());
                    }
                    omp::run::save_file_full(&path, &*c.project, Some(c.results.as_slice()), None, None)?;
                    Ok(Json::Null)
                }),
            )
        })
        .map(|_| ())
        .map_err(rt_err)
    }

    /// Exports the spatial and time-series fields of one case as a ParaView VTKHDF file.
    fn export_vtkhdf(&self, py: Python<'_>, case: usize, path: &str) -> PyResult<String> {
        let path = PathBuf::from(path);
        let local = &self.local;
        let v = py
            .allow_threads(|| {
                local.edit(
                    "pyomp export_vtkhdf",
                    Box::new(move |c| {
                        let r = c.results.iter().find(|r| r.case == case).ok_or_else(|| format!("no results for case {case}; run the study first"))?;
                        let s = omp::export::export_vtkhdf(&path, r, &omp::export::VtkOptions::default())?;
                        Ok(Json::String(format!("{} ({} bytes, {} records) {}", s.path.display(), s.bytes, s.records, s.note)))
                    }),
                )
            })
            .map_err(rt_err)?;
        Ok(v.as_str().unwrap_or("").to_string())
    }
}

/// `step(u) -> y` on a model: see `omp::cosim::CoSim`.
///
/// `CoSim` is strictly guarded by a `Mutex` so the underlying Chrono system is never accessed concurrently
/// from multiple threads while long calls (`new`, `step`, `step_n`, `step_with`, `step_selected`, `advance`,
/// `reset*`) release the Python GIL via `py.allow_threads`.
#[pyclass]
struct Stepper {
    sim: Mutex<CoSim>,
}

impl Stepper {
    fn lock(&self) -> MutexGuard<'_, CoSim> {
        self.sim.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl Stepper {
    /// Assembles `case` of the model JSON (a Transient study) for stepping. Releases the GIL during assembly.
    #[new]
    #[pyo3(signature = (project_json, case=0))]
    fn new(py: Python<'_>, project_json: &str, case: usize) -> PyResult<Self> {
        let mut p: omp::model::Project = serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
        let sim = py
            .allow_threads(|| {
                omp::migrate::migrate(&mut p);
                CoSim::open(&p, case)
            })
            .map_err(rt_err)?;
        Ok(Stepper { sim: Mutex::new(sim) })
    }

    /// Inputs (live controls) as JSON: `[{"name", "comp", "label", "unit", "min", "max", "initial"}]`.
    fn inputs(&self) -> String {
        inputs_json_of(&self.lock())
    }

    /// Outputs (result channels) as JSON: `[{"name", "comp", "channel", "unit"}]`.
    fn outputs(&self) -> String {
        outputs_json_of(&self.lock())
    }

    /// Study step [s] taken by `step`.
    fn dt(&self) -> f64 {
        self.lock().dt()
    }

    /// End time of the study [s].
    fn t_end(&self) -> f64 {
        self.lock().t_end()
    }

    /// Simulation time [s].
    fn time(&self) -> f64 {
        self.lock().time()
    }

    /// Steps taken since the assembly or the last reset.
    fn steps(&self) -> u64 {
        self.lock().steps()
    }

    /// `True` when `reset()` / `reset_in_place()` can restore the `t = 0` snapshot in-place without re-assembling.
    fn can_reset_in_place(&self) -> bool {
        self.lock().can_reset_in_place()
    }

    fn set_input(&self, index: usize, value: f64) -> PyResult<()> {
        self.lock().set_input(index, value).map_err(rt_err)
    }

    fn set_inputs(&self, values: Vec<f64>) -> PyResult<()> {
        self.lock().set_inputs(&values).map_err(rt_err)
    }

    /// Updates gravity `[gx, gy, gz]` [m/s²] in-place without rebuilding.
    fn set_gravity(&self, g: [f64; 3]) -> PyResult<()> {
        self.lock().set_gravity(g).map_err(rt_err)
    }

    /// Updates a numeric case parameter for the active case (takes effect on next reset).
    fn set_case_param(&self, name: &str, value: f64) -> PyResult<()> {
        self.lock().set_case_param(name, value).map_err(rt_err)
    }

    /// Updates a numeric component attribute by component name and key (takes effect on next reset).
    fn set_param(&self, component: &str, key: &str, value: f64) -> PyResult<()> {
        self.lock().set_param(component, key, value).map_err(rt_err)
    }

    /// One study step with the held inputs (GIL released).
    fn step(&self, py: Python<'_>) -> PyResult<()> {
        let sim = &self.sim;
        py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).step()).map_err(rt_err)
    }

    /// Takes `n` (at least 1) study steps with the held inputs in a single GIL-released call.
    fn step_n(&self, py: Python<'_>, n: usize) -> PyResult<()> {
        let sim = &self.sim;
        py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).step_n(n)).map_err(rt_err)
    }

    /// Advances by `h` seconds (a multiple of the study step); returns the number of steps (GIL released).
    fn advance(&self, py: Python<'_>, h: f64) -> PyResult<usize> {
        let sim = &self.sim;
        py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).advance(h)).map_err(rt_err)
    }

    /// All outputs now, little-endian `float64`.
    fn sample<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let y = self.lock().sample();
        Ok(PyBytes::new(py, &f64_bytes(&y)))
    }

    /// `step(u) -> y`: sets all inputs, takes one step, returns all outputs (little-endian `float64`, GIL released).
    fn step_with<'py>(&self, py: Python<'py>, u: Vec<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let sim = &self.sim;
        let y = py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).step_with(&u)).map_err(rt_err)?;
        Ok(PyBytes::new(py, &f64_bytes(&y)))
    }

    /// Sets selected inputs `in_indices`, runs `n` steps and returns selected outputs `out_indices` (little-endian `float64`)
    /// in a single GIL-released call.
    fn step_selected<'py>(
        &self,
        py: Python<'py>,
        in_indices: Vec<usize>,
        u: Vec<f64>,
        n: usize,
        out_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if in_indices.len() != u.len() {
            return Err(PyValueError::new_err(format!("{} input value(s) given, {} index(es) expected", u.len(), in_indices.len())));
        }
        let sim = &self.sim;
        let y = py
            .allow_threads(|| -> Result<Vec<f64>, String> {
                let mut g = sim.lock().unwrap_or_else(|e| e.into_inner());
                for (&idx, &v) in in_indices.iter().zip(u.iter()) {
                    g.set_input(idx, v)?;
                }
                g.step_n(n)?;
                let full = g.sample();
                let mut out = Vec::with_capacity(out_indices.len());
                for &k in &out_indices {
                    let val = *full.get(k).ok_or_else(|| format!("output index {k} out of range (model has {})", full.len()))?;
                    out.push(val);
                }
                Ok(out)
            })
            .map_err(rt_err)?;
        Ok(PyBytes::new(py, &f64_bytes(&y)))
    }

    /// Resets the model to time 0 using fast in-place restore when supported, falling back to full re-assembly otherwise (GIL released).
    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        let sim = &self.sim;
        py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).reset()).map_err(rt_err)
    }

    /// Resets to time 0, returning `True` if fast in-place restore was used or `False` if it fell back to full re-assembly (GIL released).
    fn reset_in_place(&self, py: Python<'_>) -> PyResult<bool> {
        let sim = &self.sim;
        py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).reset_in_place()).map_err(rt_err)
    }

    /// Forces full teardown and re-assembly back to time 0 (GIL released).
    fn reset_full(&self, py: Python<'_>) -> PyResult<()> {
        let sim = &self.sim;
        py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).reset_full()).map_err(rt_err)
    }

    /// Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`),
    /// as `(component_name, kind)` pairs.
    fn sensor_names(&self) -> Vec<(String, String)> {
        self.lock().sensor_names()
    }

    /// Latest raw RGBA8 frame for color camera `comp`: `(width, height, time_s, rgba_bytes)` or `None`.
    /// Releases the Python GIL while copying the native frame buffer.
    fn camera_rgba<'py>(&self, py: Python<'py>, comp: &str) -> Option<(u32, u32, f64, Bound<'py, PyBytes>)> {
        let sim = &self.sim;
        let raw = py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).camera_rgba(comp));
        raw.map(|(w, h, t, buf)| (w, h, t, PyBytes::new(py, &buf)))
    }

    /// Latest raw depth frame for depth camera `comp`: `(width, height, time_s, depth_f32_le_bytes)` or `None`.
    /// Releases the Python GIL while packing the native depth buffer.
    fn camera_depth<'py>(&self, py: Python<'py>, comp: &str) -> Option<(u32, u32, f64, Bound<'py, PyBytes>)> {
        let sim = &self.sim;
        let raw = py.allow_threads(|| {
            sim.lock()
                .unwrap_or_else(|e| e.into_inner())
                .camera_depth(comp)
                .map(|(w, h, t, d)| (w, h, t, f32_bytes(&d)))
        });
        raw.map(|(w, h, t, bytes)| (w, h, t, PyBytes::new(py, &bytes)))
    }

    /// Latest raw LiDAR XYZI point cloud for `comp`: `(time_s, n_points, xyzi_f32_le_bytes)` or `None`.
    /// Releases the Python GIL while packing the native point cloud buffer.
    fn lidar_points<'py>(&self, py: Python<'py>, comp: &str) -> Option<(f64, usize, Bound<'py, PyBytes>)> {
        let sim = &self.sim;
        let raw = py.allow_threads(|| {
            sim.lock()
                .unwrap_or_else(|e| e.into_inner())
                .lidar_points(comp)
                .map(|(t, pts)| (t, pts.len(), lidar_f32_bytes(&pts)))
        });
        raw.map(|(t, n, bytes)| (t, n, PyBytes::new(py, &bytes)))
    }

    /// Log lines of the solvers since the last call.
    fn take_log(&self) -> Vec<String> {
        self.lock().take_log()
    }
}

struct VecEnvState {
    envs: Vec<CoSim>,
    in_indices: Vec<usize>,
    out_indices: Vec<usize>,
    action_low: Vec<f64>,
    action_high: Vec<f64>,
}

/// `N` (`1..=256`) independent `CoSim` environments stepped in parallel across CPU cores via Rayon
/// with the Python GIL released.
#[pyclass]
struct NativeVecEnv {
    state: Mutex<VecEnvState>,
    num_envs: usize,
    dt: f64,
    t_end: f64,
    inputs_json: String,
    outputs_json: String,
    n_all_inputs: usize,
    n_all_outputs: usize,
}

impl NativeVecEnv {
    fn lock(&self) -> MutexGuard<'_, VecEnvState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl NativeVecEnv {
    /// Constructs `num_envs` (`1..=256`) independent instances of `case` of `project_json`.
    /// Releases the GIL during assembly and caps per-env Chrono OpenMP threads when `study.threads == 0`
    /// so Rayon × OpenMP do not oversubscribe CPU cores.
    #[new]
    #[pyo3(signature = (project_json, num_envs, case=0, in_indices=None, out_indices=None))]
    fn new(
        py: Python<'_>,
        project_json: &str,
        num_envs: usize,
        case: usize,
        in_indices: Option<Vec<usize>>,
        out_indices: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        if num_envs == 0 || num_envs > MAX_VEC_ENVS {
            return Err(PyValueError::new_err(format!("num_envs must be in 1..={MAX_VEC_ENVS}, got {num_envs}")));
        }
        let mut p: omp::model::Project = serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
        let per_env_threads = if num_envs > 1 {
            // Pin each Chrono instance to 1 OpenMP thread when stepping multiple environments
            // concurrently on Rayon threads to prevent nested Rayon x OpenMP oversubscription
            // and concurrent races inside Bullet's global OpenMP task scheduler.
            Some(1)
        } else {
            None
        };
        let envs = py
            .allow_threads(|| -> Result<Vec<CoSim>, String> {
                omp::migrate::migrate(&mut p);
                let mut list = Vec::with_capacity(num_envs);
                for _ in 0..num_envs {
                    list.push(CoSim::open_with_threads(&p, case, per_env_threads)?);
                }
                Ok(list)
            })
            .map_err(rt_err)?;

        let first = &envs[0];
        let n_all_inputs = first.inputs().len();
        let n_all_outputs = first.outputs().len();
        let in_idx = match in_indices {
            Some(v) => {
                for &i in &v {
                    if i >= n_all_inputs {
                        return Err(PyValueError::new_err(format!("input index {i} out of range (model has {n_all_inputs})")));
                    }
                }
                v
            }
            None => (0..n_all_inputs).collect(),
        };
        let out_idx = match out_indices {
            Some(v) => {
                for &i in &v {
                    if i >= n_all_outputs {
                        return Err(PyValueError::new_err(format!("output index {i} out of range (model has {n_all_outputs})")));
                    }
                }
                v
            }
            None => (0..n_all_outputs).collect(),
        };
        let all_in = first.inputs();
        let action_low: Vec<f64> = in_idx.iter().map(|&i| all_in[i].min).collect();
        let action_high: Vec<f64> = in_idx.iter().map(|&i| all_in[i].max).collect();
        let dt = first.dt();
        let t_end = first.t_end();
        let inputs_json = inputs_json_of(first);
        let outputs_json = outputs_json_of(first);

        Ok(NativeVecEnv {
            state: Mutex::new(VecEnvState { envs, in_indices: in_idx, out_indices: out_idx, action_low, action_high }),
            num_envs,
            dt,
            t_end,
            inputs_json,
            outputs_json,
            n_all_inputs,
            n_all_outputs,
        })
    }

    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn dt(&self) -> f64 {
        self.dt
    }

    fn t_end(&self) -> f64 {
        self.t_end
    }

    fn inputs(&self) -> String {
        self.inputs_json.clone()
    }

    fn outputs(&self) -> String {
        self.outputs_json.clone()
    }

    fn can_reset_in_place(&self) -> bool {
        self.lock().envs.iter().all(CoSim::can_reset_in_place)
    }

    /// Selects which model input and output channel indices are exposed by `step` and `reset`.
    fn set_selection(&self, in_indices: Vec<usize>, out_indices: Vec<usize>) -> PyResult<()> {
        for &i in &in_indices {
            if i >= self.n_all_inputs {
                return Err(PyValueError::new_err(format!("input index {i} out of range (model has {})", self.n_all_inputs)));
            }
        }
        for &i in &out_indices {
            if i >= self.n_all_outputs {
                return Err(PyValueError::new_err(format!("output index {i} out of range (model has {})", self.n_all_outputs)));
            }
        }
        let mut st = self.lock();
        let (action_low, action_high) = {
            let all_in = st.envs[0].inputs();
            (
                in_indices.iter().map(|&i| all_in[i].min).collect(),
                in_indices.iter().map(|&i| all_in[i].max).collect(),
            )
        };
        st.action_low = action_low;
        st.action_high = action_high;
        st.in_indices = in_indices;
        st.out_indices = out_indices;
        Ok(())
    }

    /// Resets all environments (`indices=None`) or only the given environment indices in parallel via Rayon
    /// using fast in-place reset (GIL released).
    ///
    /// Returns `(obs_bytes, times_bytes, in_place_flags)`:
    /// * `obs_bytes`: little-endian `float64` of shape `(num_envs, n_out)`
    /// * `times_bytes`: little-endian `float64` of shape `(num_envs,)`
    /// * `in_place_flags`: `Vec<bool>` of length `num_envs` (`true` for each env reset via in-place snapshot)
    #[pyo3(signature = (indices=None))]
    fn reset<'py>(&self, py: Python<'py>, indices: Option<Vec<usize>>) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Vec<bool>)> {
        let mut mask = vec![false; self.num_envs];
        match &indices {
            None => mask.fill(true),
            Some(idxs) => {
                for &i in idxs {
                    if i >= self.num_envs {
                        return Err(PyValueError::new_err(format!("env index {i} out of range (num_envs={})", self.num_envs)));
                    }
                    mask[i] = true;
                }
            }
        }
        let state = &self.state;
        let num_envs = self.num_envs;
        let (obs_flat, times, in_place_flags) = py
            .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>, Vec<bool>), String> {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                let VecEnvState { envs, out_indices, .. } = &mut *st;
                let n_out = out_indices.len();
                let per_env: Result<Vec<(Vec<f64>, f64, bool)>, String> = envs
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, env)| {
                        let in_place = if mask[i] { env.reset_in_place()? } else { false };
                        let full = env.sample();
                        let obs: Vec<f64> = out_indices.iter().map(|&k| full[k]).collect();
                        let t = env.time();
                        Ok((obs, t, in_place))
                    })
                    .collect();
                let per_env = per_env?;
                let mut obs_flat = Vec::with_capacity(num_envs * n_out);
                let mut times = Vec::with_capacity(num_envs);
                let mut flags = Vec::with_capacity(num_envs);
                for (o, t, ip) in per_env {
                    obs_flat.extend_from_slice(&o);
                    times.push(t);
                    flags.push(ip);
                }
                Ok((obs_flat, times, flags))
            })
            .map_err(rt_err)?;
        Ok((PyBytes::new(py, &f64_bytes(&obs_flat)), PyBytes::new(py, &f64_bytes(&times)), in_place_flags))
    }

    /// Steps all `num_envs` environments in parallel across CPU cores via Rayon (GIL released).
    ///
    /// * `actions_bytes`: little-endian `float64` buffer of shape `(num_envs, n_in)` (row-major)
    /// * `action_repeat`: number of study steps `dt` taken per environment (at least 1)
    /// * `clip_actions`: clamp each action to the corresponding control's `[min, max]` range
    ///
    /// Returns `(obs_bytes, times_bytes)` with shapes `(num_envs, n_out)` and `(num_envs,)`.
    #[pyo3(signature = (actions_bytes, action_repeat=1, clip_actions=true))]
    fn step<'py>(
        &self,
        py: Python<'py>,
        actions_bytes: &[u8],
        action_repeat: usize,
        clip_actions: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        if actions_bytes.len() % 8 != 0 {
            return Err(PyValueError::new_err("actions_bytes length must be a multiple of 8 (float64)"));
        }
        let actions: Vec<f64> = actions_bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let expected = self.num_envs * self.lock().in_indices.len();
        if actions.len() != expected {
            return Err(PyValueError::new_err(format!("expected {expected} action value(s), got {}", actions.len())));
        }
        let repeat = action_repeat.max(1);
        let state = &self.state;
        let num_envs = self.num_envs;
        let (obs_flat, times) = py
            .allow_threads(|| -> Result<(Vec<f64>, Vec<f64>), String> {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                let VecEnvState { envs, in_indices, out_indices, action_low, action_high } = &mut *st;
                let n_in = in_indices.len();
                let n_out = out_indices.len();
                if actions.len() != num_envs * n_in {
                    return Err(format!("expected {} action value(s), got {}", num_envs * n_in, actions.len()));
                }
                let per_env: Result<Vec<(Vec<f64>, f64)>, String> = envs
                    .par_iter_mut()
                    .enumerate()
                    .map(|(env_i, env)| {
                        let row = &actions[env_i * n_in..(env_i + 1) * n_in];
                        for (j, &idx) in in_indices.iter().enumerate() {
                            let mut v = row[j];
                            if !v.is_finite() {
                                return Err(format!("env {env_i} input {j}: action is not finite"));
                            }
                            if clip_actions {
                                v = v.clamp(action_low[j], action_high[j]);
                            }
                            env.set_input(idx, v)?;
                        }
                        env.step_n(repeat)?;
                        let full = env.sample();
                        let obs: Vec<f64> = out_indices.iter().map(|&k| full[k]).collect();
                        let t = env.time();
                        Ok((obs, t))
                    })
                    .collect();
                let per_env = per_env?;
                let mut obs_flat = Vec::with_capacity(num_envs * n_out);
                let mut times = Vec::with_capacity(num_envs);
                for (o, t) in per_env {
                    obs_flat.extend_from_slice(&o);
                    times.push(t);
                }
                Ok((obs_flat, times))
            })
            .map_err(rt_err)?;
        Ok((PyBytes::new(py, &f64_bytes(&obs_flat)), PyBytes::new(py, &f64_bytes(&times))))
    }

    /// Samples current selected outputs and simulation times across all environments in parallel (GIL released).
    fn sample<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let state = &self.state;
        let num_envs = self.num_envs;
        let (obs_flat, times) = py.allow_threads(|| {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let VecEnvState { envs, out_indices, .. } = &mut *st;
            let n_out = out_indices.len();
            let per_env: Vec<(Vec<f64>, f64)> = envs
                .par_iter_mut()
                .map(|env| {
                    let full = env.sample();
                    let obs: Vec<f64> = out_indices.iter().map(|&k| full[k]).collect();
                    let t = env.time();
                    (obs, t)
                })
                .collect();
            let mut obs_flat = Vec::with_capacity(num_envs * n_out);
            let mut times = Vec::with_capacity(num_envs);
            for (o, t) in per_env {
                obs_flat.extend_from_slice(&o);
                times.push(t);
            }
            (obs_flat, times)
        });
        Ok((PyBytes::new(py, &f64_bytes(&obs_flat)), PyBytes::new(py, &f64_bytes(&times))))
    }

    /// Current simulation times [s] of all environments as little-endian `float64[num_envs]`.
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut st = self.lock();
        let ts: Vec<f64> = st.envs.iter_mut().map(CoSim::time).collect();
        PyBytes::new(py, &f64_bytes(&ts))
    }

    /// Updates gravity `[gx, gy, gz]` [m/s²] in-place on environment `env_index`.
    fn set_gravity(&self, env_index: usize, g: [f64; 3]) -> PyResult<()> {
        let mut st = self.lock();
        let env = st.envs.get_mut(env_index).ok_or_else(|| PyValueError::new_err(format!("env index {env_index} out of range (num_envs={})", self.num_envs)))?;
        env.set_gravity(g).map_err(rt_err)
    }

    /// Updates a numeric case parameter on environment `env_index` (takes effect on next reset of that env).
    fn set_case_param(&self, env_index: usize, name: &str, value: f64) -> PyResult<()> {
        let mut st = self.lock();
        let env = st.envs.get_mut(env_index).ok_or_else(|| PyValueError::new_err(format!("env index {env_index} out of range (num_envs={})", self.num_envs)))?;
        env.set_case_param(name, value).map_err(rt_err)
    }

    /// Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`),
    /// as `(component_name, kind)` pairs.
    fn sensor_names(&self) -> Vec<(String, String)> {
        self.lock().envs[0].sensor_names()
    }

    /// Latest raw RGBA8 frame for color camera `comp` across all environments (GIL released, parallel extraction).
    fn camera_rgba<'py>(&self, py: Python<'py>, comp: &str) -> Vec<Option<(u32, u32, f64, Bound<'py, PyBytes>)>> {
        let state = &self.state;
        let frames: Vec<Option<(u32, u32, f64, Vec<u8>)>> = py.allow_threads(|| {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            st.envs.par_iter_mut().map(|env| env.camera_rgba(comp)).collect()
        });
        frames
            .into_iter()
            .map(|opt| opt.map(|(w, h, t, buf)| (w, h, t, PyBytes::new(py, &buf))))
            .collect()
    }

    /// Latest raw depth frame for depth camera `comp` across all environments (GIL released, parallel packing).
    fn camera_depth<'py>(&self, py: Python<'py>, comp: &str) -> Vec<Option<(u32, u32, f64, Bound<'py, PyBytes>)>> {
        let state = &self.state;
        let frames: Vec<Option<(u32, u32, f64, Vec<u8>)>> = py.allow_threads(|| {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            st.envs
                .par_iter_mut()
                .map(|env| env.camera_depth(comp).map(|(w, h, t, d)| (w, h, t, f32_bytes(&d))))
                .collect()
        });
        frames
            .into_iter()
            .map(|opt| opt.map(|(w, h, t, bytes)| (w, h, t, PyBytes::new(py, &bytes))))
            .collect()
    }

    /// Latest raw LiDAR XYZI point cloud for `comp` across all environments (GIL released, parallel packing).
    fn lidar_points<'py>(&self, py: Python<'py>, comp: &str) -> Vec<Option<(f64, usize, Bound<'py, PyBytes>)>> {
        let state = &self.state;
        let scans: Vec<Option<(f64, usize, Vec<u8>)>> = py.allow_threads(|| {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            st.envs
                .par_iter_mut()
                .map(|env| env.lidar_points(comp).map(|(t, pts)| (t, pts.len(), lidar_f32_bytes(&pts))))
                .collect()
        });
        scans
            .into_iter()
            .map(|opt| opt.map(|(t, n, bytes)| (t, n, PyBytes::new(py, &bytes))))
            .collect()
    }

    /// Updates a numeric component attribute on environment `env_index` (takes effect on next reset of that env).
    fn set_param(&self, env_index: usize, component: &str, key: &str, value: f64) -> PyResult<()> {
        let mut st = self.lock();
        let env = st.envs.get_mut(env_index).ok_or_else(|| PyValueError::new_err(format!("env index {env_index} out of range (num_envs={})", self.num_envs)))?;
        env.set_param(component, key, value).map_err(rt_err)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Session>()?;
    m.add_class::<Stepper>()?;
    m.add_class::<NativeVecEnv>()?;
    m.add("__version__", omp::VERSION)?;
    Ok(())
}

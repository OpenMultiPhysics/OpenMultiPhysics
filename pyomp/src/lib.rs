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
use pyo3::types::{PyByteArray, PyBytes};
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
    #[cfg(target_endian = "little")]
    {
        let n_bytes = std::mem::size_of_val(values);
        let mut out = vec![0u8; n_bytes];
        if n_bytes > 0 {
            // SAFETY: f64 is a plain-old-data primitive with no padding; on little-endian targets
            // its in-memory bytes match IEEE 754 little-endian representation.
            unsafe {
                std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), out.as_mut_ptr(), n_bytes);
            }
        }
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(values.len() * 8);
        for x in values {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

fn pybytes_from_f64<'py>(py: Python<'py>, values: &[f64]) -> Bound<'py, PyBytes> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f64 has no padding bytes and native byte order is little-endian.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
        PyBytes::new(py, bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        PyBytes::new(py, &f64_bytes(values))
    }
}

fn copy_f32_le_into(values: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), std::mem::size_of_val(values));
    #[cfg(target_endian = "little")]
    {
        if !dst.is_empty() {
            // SAFETY: f32 has no padding bytes and native byte order is little-endian.
            unsafe {
                std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), dst.as_mut_ptr(), dst.len());
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (chunk, x) in dst.chunks_exact_mut(4).zip(values.iter()) {
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }
}

fn pybytes_from_f32<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyBytes> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has no padding bytes and native byte order is little-endian.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
        PyBytes::new(py, bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = vec![0u8; values.len() * 4];
        copy_f32_le_into(values, &mut out);
        PyBytes::new(py, &out)
    }
}

fn copy_lidar_le_into(points: &[[f32; 4]], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), std::mem::size_of_val(points));
    #[cfg(target_endian = "little")]
    {
        if !dst.is_empty() {
            // SAFETY: [f32; 4] is tightly packed with no padding bytes and native order is little-endian.
            unsafe {
                std::ptr::copy_nonoverlapping(points.as_ptr().cast::<u8>(), dst.as_mut_ptr(), dst.len());
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (chunk, p) in dst.chunks_exact_mut(16).zip(points.iter()) {
            for (c4, x) in chunk.chunks_exact_mut(4).zip(p.iter()) {
                c4.copy_from_slice(&x.to_le_bytes());
            }
        }
    }
}

fn pybytes_from_lidar_f32<'py>(py: Python<'py>, points: &[[f32; 4]]) -> Bound<'py, PyBytes> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: [f32; 4] has no padding bytes and native byte order is little-endian.
        let bytes = unsafe { std::slice::from_raw_parts(points.as_ptr().cast::<u8>(), std::mem::size_of_val(points)) };
        PyBytes::new(py, bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = vec![0u8; points.len() * 16];
        copy_lidar_le_into(points, &mut out);
        PyBytes::new(py, &out)
    }
}

fn read_f64_le_into(bytes: &[u8], dst: &mut Vec<f64>) {
    let n = bytes.len() / 8;
    dst.resize(n, 0.0);
    #[cfg(target_endian = "little")]
    {
        if !bytes.is_empty() {
            // SAFETY: `copy_nonoverlapping` handles arbitrary source alignment; f64 is POD little-endian.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), n * 8);
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (slot, c) in dst.iter_mut().zip(bytes.chunks_exact(8)) {
            *slot = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        }
    }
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
    Json::Array(
        sim.outputs()
            .iter()
            .map(|o| json!({"name": o.name, "comp": o.comp, "channel": o.channel, "unit": o.unit}))
            .collect(),
    )
    .to_string()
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

impl Session {
    fn call_tool_json(&self, py: Python<'_>, tool: &str, args: &Json) -> PyResult<String> {
        self.cancel.store(false, Ordering::Relaxed);
        let local = &self.local;
        let cancel = &self.cancel;
        py.allow_threads(|| tools::call_tool(local, tool, args, cancel)).map_err(rt_err)
    }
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
            serde_json::from_str(args_json)
                .map_err(|e| PyValueError::new_err(format!("arguments are not valid JSON: {e}")))?
        };
        self.call_tool_json(py, tool, &args)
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
            .edit(
                "pyomp project",
                Box::new(|c| serde_json::to_value(&*omp::subassembly::rooted(c.project)).map_err(|e| e.to_string())),
            )
            .map_err(rt_err)?;
        Ok(v.to_string())
    }

    /// Replaces the open model with the model JSON `text` (older model formats are migrated).
    fn load_project_json(&self, text: &str) -> PyResult<()> {
        let mut p: omp::model::Project =
            serde_json::from_str(text).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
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
                    let r = c
                        .results
                        .iter()
                        .find(|r| r.case == case)
                        .ok_or_else(|| format!("no results for case {case}; run the study first"))?;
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
                        let r = c
                            .results
                            .iter()
                            .find(|r| r.case == case)
                            .ok_or_else(|| format!("no results for case {case}; run the study first"))?;
                        let s = omp::export::export_vtkhdf(&path, r, &omp::export::VtkOptions::default())?;
                        Ok(Json::String(format!(
                            "{} ({} bytes, {} records) {}",
                            s.path.display(),
                            s.bytes,
                            s.records,
                            s.note
                        )))
                    }),
                )
            })
            .map_err(rt_err)?;
        Ok(v.as_str().unwrap_or("").to_string())
    }

    /// Executes a parametric B-rep CAD batch (`vars`, `steps`, `assertions`, `rollback_on_error`)
    /// on assembly `assembly_name` (created if missing) and returns the JSON report (GIL released).
    fn cad_brep_batch(&self, py: Python<'_>, assembly_name: &str, batch_json: &str) -> PyResult<String> {
        let mut args: Json = serde_json::from_str(batch_json)
            .map_err(|e| PyValueError::new_err(format!("batch_json is not valid JSON: {e}")))?;
        let Some(obj) = args.as_object_mut() else {
            return Err(PyValueError::new_err("batch_json must be a JSON object"));
        };
        obj.insert("assembly".to_string(), json!(assembly_name));
        self.call_tool_json(py, "cad_brep_batch", &args)
    }

    /// Returns exact SI mass properties and bounding-box measurements (JSON) for `assembly_name` (GIL released).
    fn cad_brep_measure(&self, py: Python<'_>, assembly_name: &str) -> PyResult<String> {
        let args = json!({ "assembly": assembly_name });
        self.call_tool_json(py, "cad_brep_measure", &args)
    }

    /// Returns B-rep face, edge, and vertex topology metadata (JSON) for `assembly_name` (GIL released).
    fn cad_brep_topology(&self, py: Python<'_>, assembly_name: &str) -> PyResult<String> {
        let args = json!({ "assembly": assembly_name });
        self.call_tool_json(py, "cad_brep_topology", &args)
    }

    /// Returns available B-rep CAD commands and parameter documentation (JSON), optionally filtered (GIL released).
    #[pyo3(signature = (filter=None))]
    fn cad_brep_help(&self, py: Python<'_>, filter: Option<&str>) -> PyResult<String> {
        let args = match filter {
            Some(f) => json!({ "filter": f }),
            None => json!({}),
        };
        self.call_tool_json(py, "cad_brep_help", &args)
    }

    /// Converts assembly `assembly_name` into live OMP model bodies, joints, and connections (JSON report, GIL released).
    fn cad_convert_to_model(&self, py: Python<'_>, assembly_name: &str) -> PyResult<String> {
        let args = json!({ "assembly": assembly_name });
        self.call_tool_json(py, "cad_convert_to_model", &args)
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
        let mut p: omp::model::Project =
            serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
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
        Ok(pybytes_from_f64(py, &y))
    }

    /// Selected outputs `out_indices` now, little-endian `float64` (evaluates only requested channels).
    fn sample_selected<'py>(&self, py: Python<'py>, out_indices: Vec<usize>) -> PyResult<Bound<'py, PyBytes>> {
        let mut y = vec![0.0; out_indices.len()];
        self.lock().sample_selected_into(&out_indices, &mut y).map_err(rt_err)?;
        Ok(pybytes_from_f64(py, &y))
    }

    /// `step(u) -> y`: sets all inputs, takes one step, returns all outputs (little-endian `float64`, GIL released).
    fn step_with<'py>(&self, py: Python<'py>, u: Vec<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let sim = &self.sim;
        let y = py.allow_threads(|| sim.lock().unwrap_or_else(|e| e.into_inner()).step_with(&u)).map_err(rt_err)?;
        Ok(pybytes_from_f64(py, &y))
    }

    /// Sets selected inputs `in_indices` from little-endian `float64` buffer `u_bytes`, runs `n` steps and returns
    /// `(obs_bytes, time_s)` for selected outputs `out_indices` in a single GIL-released call.
    fn step_selected<'py>(
        &self,
        py: Python<'py>,
        in_indices: Vec<usize>,
        u_bytes: &[u8],
        n: usize,
        out_indices: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyBytes>, f64)> {
        if u_bytes.len() % 8 != 0 {
            return Err(PyValueError::new_err("u_bytes length must be a multiple of 8 (float64)"));
        }
        let n_u = u_bytes.len() / 8;
        if in_indices.len() != n_u {
            return Err(PyValueError::new_err(format!(
                "{n_u} input value(s) given, {} index(es) expected",
                in_indices.len()
            )));
        }
        let mut u = Vec::with_capacity(n_u);
        read_f64_le_into(u_bytes, &mut u);
        let sim = &self.sim;
        let (y, t) = py
            .allow_threads(|| -> Result<(Vec<f64>, f64), String> {
                let mut g = sim.lock().unwrap_or_else(|e| e.into_inner());
                for (&idx, &v) in in_indices.iter().zip(u.iter()) {
                    g.set_input(idx, v)?;
                }
                g.step_n(n)?;
                let mut out = vec![0.0; out_indices.len()];
                g.sample_selected_into(&out_indices, &mut out)?;
                let t = g.time();
                Ok((out, t))
            })
            .map_err(rt_err)?;
        Ok((pybytes_from_f64(py, &y), t))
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
    fn camera_rgba<'py>(&self, py: Python<'py>, comp: &str) -> Option<(u32, u32, f64, Bound<'py, PyBytes>)> {
        let g = self.lock();
        g.camera_rgba_ref(comp).map(|(w, h, t, buf)| (w, h, t, PyBytes::new(py, buf)))
    }

    /// Latest raw depth frame for depth camera `comp`: `(width, height, time_s, depth_f32_le_bytes)` or `None`.
    fn camera_depth<'py>(&self, py: Python<'py>, comp: &str) -> Option<(u32, u32, f64, Bound<'py, PyBytes>)> {
        let g = self.lock();
        g.camera_depth_ref(comp).map(|(w, h, t, d)| (w, h, t, pybytes_from_f32(py, d)))
    }

    /// Latest raw LiDAR XYZI point cloud for `comp`: `(time_s, n_points, xyzi_f32_le_bytes)` or `None`.
    fn lidar_points<'py>(&self, py: Python<'py>, comp: &str) -> Option<(f64, usize, Bound<'py, PyBytes>)> {
        let g = self.lock();
        g.lidar_points_ref(comp).map(|(t, pts)| (t, pts.len(), pybytes_from_lidar_f32(py, pts)))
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
    obs_buf: Vec<f64>,
    times_buf: Vec<f64>,
    actions_buf: Vec<f64>,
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
        let mut p: omp::model::Project =
            serde_json::from_str(project_json).map_err(|e| PyValueError::new_err(format!("not a model: {e}")))?;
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
                        return Err(PyValueError::new_err(format!(
                            "input index {i} out of range (model has {n_all_inputs})"
                        )));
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
                        return Err(PyValueError::new_err(format!(
                            "output index {i} out of range (model has {n_all_outputs})"
                        )));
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

        let obs_buf = vec![0.0; num_envs * out_idx.len()];
        let times_buf = vec![0.0; num_envs];
        let actions_buf = vec![0.0; num_envs * in_idx.len()];

        Ok(NativeVecEnv {
            state: Mutex::new(VecEnvState {
                envs,
                in_indices: in_idx,
                out_indices: out_idx,
                action_low,
                action_high,
                obs_buf,
                times_buf,
                actions_buf,
            }),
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
                return Err(PyValueError::new_err(format!(
                    "input index {i} out of range (model has {})",
                    self.n_all_inputs
                )));
            }
        }
        for &i in &out_indices {
            if i >= self.n_all_outputs {
                return Err(PyValueError::new_err(format!(
                    "output index {i} out of range (model has {})",
                    self.n_all_outputs
                )));
            }
        }
        let mut st = self.lock();
        let (action_low, action_high) = {
            let all_in = st.envs[0].inputs();
            (in_indices.iter().map(|&i| all_in[i].min).collect(), in_indices.iter().map(|&i| all_in[i].max).collect())
        };
        st.action_low = action_low;
        st.action_high = action_high;
        st.obs_buf.resize(self.num_envs * out_indices.len(), 0.0);
        st.obs_buf.fill(0.0);
        st.actions_buf.resize(self.num_envs * in_indices.len(), 0.0);
        st.in_indices = in_indices;
        st.out_indices = out_indices;
        Ok(())
    }

    /// Resets all environments (`indices=None`) or only the given environment indices in parallel via Rayon
    /// using fast in-place reset (GIL released).
    ///
    /// Untouched environments (`mask[i] == false`) are neither reset nor sampled so their internal solver state
    /// (including circuit max-hold channels) and cached observation rows remain undisturbed.
    ///
    /// Returns `(obs_bytes, times_bytes, in_place_flags)`:
    /// * `obs_bytes`: little-endian `float64` of shape `(num_envs, n_out)`
    /// * `times_bytes`: little-endian `float64` of shape `(num_envs,)`
    /// * `in_place_flags`: `Vec<bool>` of length `num_envs` (`true` for each env reset via in-place snapshot)
    #[pyo3(signature = (indices=None))]
    fn reset<'py>(
        &self,
        py: Python<'py>,
        indices: Option<Vec<usize>>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Vec<bool>)> {
        let mut mask = vec![false; self.num_envs];
        match &indices {
            None => mask.fill(true),
            Some(idxs) => {
                for &i in idxs {
                    if i >= self.num_envs {
                        return Err(PyValueError::new_err(format!(
                            "env index {i} out of range (num_envs={})",
                            self.num_envs
                        )));
                    }
                    mask[i] = true;
                }
            }
        }
        let state = &self.state;
        let num_envs = self.num_envs;
        let in_place_flags = py
            .allow_threads(|| -> Result<Vec<bool>, String> {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                let VecEnvState { envs, out_indices, obs_buf, times_buf, .. } = &mut *st;
                let n_out = out_indices.len();
                let mut flags = vec![false; num_envs];
                if n_out > 0 {
                    envs.par_iter_mut()
                        .zip(obs_buf.par_chunks_mut(n_out))
                        .zip(times_buf.par_iter_mut())
                        .zip(flags.par_iter_mut())
                        .enumerate()
                        .try_for_each(|(i, (((env, obs_row), t_slot), ip_slot))| -> Result<(), String> {
                            if !mask[i] {
                                return Ok(());
                            }
                            *ip_slot = env.reset_in_place()?;
                            env.sample_selected_into(out_indices, obs_row)?;
                            *t_slot = env.time();
                            Ok(())
                        })?;
                } else {
                    envs.par_iter_mut()
                        .zip(times_buf.par_iter_mut())
                        .zip(flags.par_iter_mut())
                        .enumerate()
                        .try_for_each(|(i, ((env, t_slot), ip_slot))| -> Result<(), String> {
                            if !mask[i] {
                                return Ok(());
                            }
                            *ip_slot = env.reset_in_place()?;
                            env.sample_selected_into(out_indices, &mut [])?;
                            *t_slot = env.time();
                            Ok(())
                        })?;
                }
                Ok(flags)
            })
            .map_err(rt_err)?;
        let st = self.lock();
        Ok((pybytes_from_f64(py, &st.obs_buf), pybytes_from_f64(py, &st.times_buf), in_place_flags))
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
        let n_vals = actions_bytes.len() / 8;
        let repeat = action_repeat.max(1);
        let state = &self.state;
        let num_envs = self.num_envs;
        enum StepErr {
            Value(String),
            Runtime(String),
        }
        py.allow_threads(|| -> Result<(), StepErr> {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let expected = num_envs * st.in_indices.len();
            if n_vals != expected {
                return Err(StepErr::Value(format!("expected {expected} action value(s), got {n_vals}")));
            }
            read_f64_le_into(actions_bytes, &mut st.actions_buf);
            let VecEnvState { envs, in_indices, out_indices, action_low, action_high, obs_buf, times_buf, actions_buf } = &mut *st;
            let n_in = in_indices.len();
            let n_out = out_indices.len();
            if n_out > 0 {
                envs.par_iter_mut()
                    .zip(obs_buf.par_chunks_mut(n_out))
                    .zip(times_buf.par_iter_mut())
                    .enumerate()
                    .try_for_each(|(env_i, ((env, obs_row), t_slot))| -> Result<(), String> {
                        let row = &actions_buf[env_i * n_in..(env_i + 1) * n_in];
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
                        env.sample_selected_into(out_indices, obs_row)?;
                        *t_slot = env.time();
                        Ok(())
                    })
                    .map_err(StepErr::Runtime)?;
            } else {
                envs.par_iter_mut()
                    .zip(times_buf.par_iter_mut())
                    .enumerate()
                    .try_for_each(|(env_i, (env, t_slot))| -> Result<(), String> {
                        let row = &actions_buf[env_i * n_in..(env_i + 1) * n_in];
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
                        env.sample_selected_into(out_indices, &mut [])?;
                        *t_slot = env.time();
                        Ok(())
                    })
                    .map_err(StepErr::Runtime)?;
            }
            Ok(())
        })
        .map_err(|e| match e {
            StepErr::Value(msg) => PyValueError::new_err(msg),
            StepErr::Runtime(msg) => PyRuntimeError::new_err(msg),
        })?;
        let st = self.lock();
        Ok((pybytes_from_f64(py, &st.obs_buf), pybytes_from_f64(py, &st.times_buf)))
    }

    /// Samples current selected outputs and simulation times across all environments in parallel (GIL released).
    fn sample<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let state = &self.state;
        py.allow_threads(|| -> Result<(), String> {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let VecEnvState { envs, out_indices, obs_buf, times_buf, .. } = &mut *st;
            let n_out = out_indices.len();
            if n_out > 0 {
                envs.par_iter_mut().zip(obs_buf.par_chunks_mut(n_out)).zip(times_buf.par_iter_mut()).try_for_each(
                    |((env, obs_row), t_slot)| -> Result<(), String> {
                        env.sample_selected_into(out_indices, obs_row)?;
                        *t_slot = env.time();
                        Ok(())
                    },
                )?;
            } else {
                envs.par_iter_mut().zip(times_buf.par_iter_mut()).try_for_each(
                    |(env, t_slot)| -> Result<(), String> {
                        env.sample_selected_into(out_indices, &mut [])?;
                        *t_slot = env.time();
                        Ok(())
                    },
                )?;
            }
            Ok(())
        })
        .map_err(rt_err)?;
        let st = self.lock();
        Ok((pybytes_from_f64(py, &st.obs_buf), pybytes_from_f64(py, &st.times_buf)))
    }

    /// Current simulation times [s] of all environments as little-endian `float64[num_envs]`.
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut st = self.lock();
        let VecEnvState { envs, times_buf, .. } = &mut *st;
        for (env, slot) in envs.iter_mut().zip(times_buf.iter_mut()) {
            *slot = env.time();
        }
        pybytes_from_f64(py, times_buf)
    }

    /// Updates gravity `[gx, gy, gz]` [m/s²] in-place on environment `env_index`.
    fn set_gravity(&self, env_index: usize, g: [f64; 3]) -> PyResult<()> {
        let mut st = self.lock();
        let env = st.envs.get_mut(env_index).ok_or_else(|| {
            PyValueError::new_err(format!("env index {env_index} out of range (num_envs={})", self.num_envs))
        })?;
        env.set_gravity(g).map_err(rt_err)
    }

    /// Updates a numeric case parameter on environment `env_index` (takes effect on next reset of that env).
    fn set_case_param(&self, env_index: usize, name: &str, value: f64) -> PyResult<()> {
        let mut st = self.lock();
        let env = st.envs.get_mut(env_index).ok_or_else(|| {
            PyValueError::new_err(format!("env index {env_index} out of range (num_envs={})", self.num_envs))
        })?;
        env.set_case_param(name, value).map_err(rt_err)
    }

    /// Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`),
    /// as `(component_name, kind)` pairs.
    fn sensor_names(&self) -> Vec<(String, String)> {
        self.lock().envs[0].sensor_names()
    }

    /// Latest raw RGBA8 frame for color camera `comp` across all environments (borrowed direct copy).
    fn camera_rgba<'py>(&self, py: Python<'py>, comp: &str) -> Vec<Option<(u32, u32, f64, Bound<'py, PyBytes>)>> {
        let st = self.lock();
        st.envs
            .iter()
            .map(|env| env.camera_rgba_ref(comp).map(|(w, h, t, buf)| (w, h, t, PyBytes::new(py, buf))))
            .collect()
    }

    /// Single-buffer parallel stacked RGBA8 extraction across all environments when every environment has a
    /// matching `(width, height)` frame. Returns `Some((width, height, bytearray))` (1x copy, writable in NumPy)
    /// or `None` if any environment has no frame yet or shapes differ.
    fn camera_rgba_stacked<'py>(
        &self,
        py: Python<'py>,
        comp: &str,
    ) -> PyResult<Option<(u32, u32, Bound<'py, PyByteArray>)>> {
        let mut st = self.lock();
        let first = match st.envs.first().and_then(|e| e.camera_rgba_ref(comp)) {
            Some((w, h, _, buf)) => (w, h, buf.len()),
            None => return Ok(None),
        };
        let (w0, h0, frame_bytes) = first;
        if frame_bytes != (w0 as usize) * (h0 as usize) * 4 {
            return Ok(None);
        }
        for env in &st.envs[1..] {
            match env.camera_rgba_ref(comp) {
                Some((w, h, _, buf)) if w == w0 && h == h0 && buf.len() == frame_bytes => {}
                _ => return Ok(None),
            }
        }
        let total = st.envs.len() * frame_bytes;
        let envs = &mut st.envs;
        let arr = PyByteArray::new_with(py, total, |dst| {
            if frame_bytes > 0 {
                envs.par_iter_mut().zip(dst.par_chunks_mut(frame_bytes)).for_each(|(env, slot)| {
                    if let Some((_, _, _, buf)) = env.camera_rgba_ref(comp) {
                        slot.copy_from_slice(buf);
                    }
                });
            }
            Ok(())
        })?;
        Ok(Some((w0, h0, arr)))
    }

    /// Latest raw depth frame for depth camera `comp` across all environments (borrowed direct copy).
    fn camera_depth<'py>(&self, py: Python<'py>, comp: &str) -> Vec<Option<(u32, u32, f64, Bound<'py, PyBytes>)>> {
        let st = self.lock();
        st.envs
            .iter()
            .map(|env| env.camera_depth_ref(comp).map(|(w, h, t, d)| (w, h, t, pybytes_from_f32(py, d))))
            .collect()
    }

    /// Single-buffer parallel stacked depth extraction across all environments when every environment has a
    /// matching `(width, height)` depth frame. Returns `Some((width, height, bytearray))` or `None`.
    fn camera_depth_stacked<'py>(
        &self,
        py: Python<'py>,
        comp: &str,
    ) -> PyResult<Option<(u32, u32, Bound<'py, PyByteArray>)>> {
        let mut st = self.lock();
        let first = match st.envs.first().and_then(|e| e.camera_depth_ref(comp)) {
            Some((w, h, _, d)) => (w, h, d.len()),
            None => return Ok(None),
        };
        let (w0, h0, n_px) = first;
        if n_px != (w0 as usize) * (h0 as usize) {
            return Ok(None);
        }
        for env in &st.envs[1..] {
            match env.camera_depth_ref(comp) {
                Some((w, h, _, d)) if w == w0 && h == h0 && d.len() == n_px => {}
                _ => return Ok(None),
            }
        }
        let frame_bytes = n_px * 4;
        let total = st.envs.len() * frame_bytes;
        let envs = &mut st.envs;
        let arr = PyByteArray::new_with(py, total, |dst| {
            if frame_bytes > 0 {
                envs.par_iter_mut().zip(dst.par_chunks_mut(frame_bytes)).for_each(|(env, slot)| {
                    if let Some((_, _, _, d)) = env.camera_depth_ref(comp) {
                        copy_f32_le_into(d, slot);
                    }
                });
            }
            Ok(())
        })?;
        Ok(Some((w0, h0, arr)))
    }

    /// Latest raw LiDAR XYZI point cloud for `comp` across all environments (borrowed direct copy).
    fn lidar_points<'py>(&self, py: Python<'py>, comp: &str) -> Vec<Option<(f64, usize, Bound<'py, PyBytes>)>> {
        let st = self.lock();
        st.envs
            .iter()
            .map(|env| env.lidar_points_ref(comp).map(|(t, pts)| (t, pts.len(), pybytes_from_lidar_f32(py, pts))))
            .collect()
    }

    /// Single-buffer parallel stacked LiDAR XYZI extraction across all environments when every environment has a
    /// scan with the same point count `n_pts`. Returns `Some((n_pts, bytearray))` or `None`.
    fn lidar_points_stacked<'py>(
        &self,
        py: Python<'py>,
        comp: &str,
    ) -> PyResult<Option<(usize, Bound<'py, PyByteArray>)>> {
        let mut st = self.lock();
        let n0 = match st.envs.first().and_then(|e| e.lidar_points_ref(comp)) {
            Some((_, pts)) => pts.len(),
            None => return Ok(None),
        };
        for env in &st.envs[1..] {
            match env.lidar_points_ref(comp) {
                Some((_, pts)) if pts.len() == n0 => {}
                _ => return Ok(None),
            }
        }
        let scan_bytes = n0 * 16;
        let total = st.envs.len() * scan_bytes;
        let envs = &mut st.envs;
        let arr = PyByteArray::new_with(py, total, |dst| {
            if scan_bytes > 0 {
                envs.par_iter_mut().zip(dst.par_chunks_mut(scan_bytes)).for_each(|(env, slot)| {
                    if let Some((_, pts)) = env.lidar_points_ref(comp) {
                        copy_lidar_le_into(pts, slot);
                    }
                });
            }
            Ok(())
        })?;
        Ok(Some((n0, arr)))
    }

    /// Updates a numeric component attribute on environment `env_index` (takes effect on next reset of that env).
    fn set_param(&self, env_index: usize, component: &str, key: &str, value: f64) -> PyResult<()> {
        let mut st = self.lock();
        let env = st.envs.get_mut(env_index).ok_or_else(|| {
            PyValueError::new_err(format!("env index {env_index} out of range (num_envs={})", self.num_envs))
        })?;
        env.set_param(component, key, value).map_err(rt_err)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    omp::init_runtime();
    m.add_class::<Session>()?;
    m.add_class::<Stepper>()?;
    m.add_class::<NativeVecEnv>()?;
    m.add("__version__", omp::VERSION)?;
    Ok(())
}

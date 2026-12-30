//! Filter set-up from a JSON description (`omp-stream --assimilate cfg.json`, scripts).
//!
//! ```json
//! {
//!   "filter": "ukf",                       // kf | enkf | etkf | ukf
//!   "model": { "kind": "rom", "file": "motor_thermal.omprom", "observe": [0] },
//!   "measured": ["Motor | temperature"],   // plant output channels forming the measurement vector y
//!   "inputs": ["Motor | copper loss"],     // plant output channels fed to the model as its input u (optional)
//!   "r": [0.25],                           // measurement variances [unit of y squared]
//!   "q": [1e-4, 1e-4],                     // process noise density per state [unit² / s] (default 0)
//!   "x0": [], "p0": [1.0, 1.0],            // initial mean (default: the ROM's stored state, or zeros) and variances (default 1)
//!   "n_ens": 64, "inflation": 1.02, "seed": 1,
//!   "names": ["x_slow", "x_fast"]          // names of the published state estimates (default x1, x2, ...)
//! }
//! ```
//!
//! Models: `{"kind": "linear", "f": [[...]], "g": [[...]], "h": [[...]], "dt": 0.01}` (`x ← F x + G u` per `dt`,
//! `y = H x`; the only model of the plain Kalman filter) or `{"kind": "rom", "file": "...omprom"}` / `{"kind":
//! "rom", "data": {...}}` (a reduced dynamical system of `crate::rom`; state = reduced state, measurement = the
//! ROM outputs listed in `observe`, default all, `y = y₀ + C x + D u` with the latest input).

use super::{DMat, EnKf, EnKfOptions, EnKfVariant, Filter, Kalman, LinearModel, StateModel, Ukf, UkfOptions};
use crate::rom::ReducedSystem;
use crate::rom::io::{RomFile, read_gz_json};
use serde::Deserialize;
use std::sync::Mutex;

/// The model inside the filter.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelConfig {
    Linear {
        f: Vec<Vec<f64>>,
        #[serde(default)]
        g: Vec<Vec<f64>>,
        h: Vec<Vec<f64>>,
        dt: f64,
    },
    Rom {
        #[serde(default)]
        file: String,
        #[serde(default)]
        data: Option<serde_json::Value>,
        #[serde(default)]
        observe: Vec<usize>,
    },
}

/// A filter set-up (see the module documentation).
#[derive(Clone, Debug, Deserialize)]
pub struct AssimConfig {
    pub filter: String,
    pub model: ModelConfig,
    pub measured: Vec<String>,
    #[serde(default)]
    pub inputs: Vec<String>,
    pub r: Vec<f64>,
    #[serde(default)]
    pub q: Vec<f64>,
    #[serde(default)]
    pub x0: Vec<f64>,
    #[serde(default)]
    pub p0: Vec<f64>,
    #[serde(default)]
    pub n_ens: Option<usize>,
    #[serde(default)]
    pub inflation: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub names: Vec<String>,
}

impl AssimConfig {
    pub fn parse(text: &str) -> Result<AssimConfig, String> {
        serde_json::from_str(text).map_err(|e| format!("assimilation config: {e}"))
    }

    pub fn load(path: &std::path::Path) -> Result<AssimConfig, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&s).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// A reduced dynamical system as a [`StateModel`]: the reduced state is the filter state, the measurement the ROM
/// outputs `observe` with the input of the last step.
pub struct RomModel {
    pub sys: ReducedSystem,
    pub observe: Vec<usize>,
    /// process noise density per state [unit² / s]
    pub q: Vec<f64>,
    last_u: Mutex<Vec<f64>>,
}

impl RomModel {
    pub fn new(sys: ReducedSystem, observe: Vec<usize>, q: Vec<f64>) -> Result<RomModel, String> {
        let p = sys.outputs.c.rows;
        let observe = if observe.is_empty() { (0..p).collect() } else { observe };
        if let Some(i) = observe.iter().find(|&&i| i >= p) {
            return Err(format!("observed ROM output {i} does not exist (the ROM has {p} outputs)"));
        }
        let m = sys.m;
        Ok(RomModel { sys, observe, q, last_u: Mutex::new(vec![0.0; m]) })
    }

    /// All ROM outputs at `x` with the latest input.
    pub fn outputs(&self, x: &[f64]) -> Vec<f64> {
        let u = self.last_u.lock().map(|u| u.clone()).unwrap_or_default();
        self.sys.output(x, &u)
    }
}

impl StateModel for RomModel {
    fn nx(&self) -> usize {
        self.sys.r
    }
    fn ny(&self) -> usize {
        self.observe.len()
    }
    fn step(&self, x: &mut [f64], u: &[f64], _t: f64, dt: f64) {
        let mut uu = vec![0.0; self.sys.m];
        for (k, v) in u.iter().take(self.sys.m).enumerate() {
            uu[k] = *v;
        }
        self.sys.step(x, &uu, dt);
        if let Ok(mut l) = self.last_u.lock() {
            *l = uu;
        }
    }
    fn observe(&self, x: &[f64], y: &mut [f64]) {
        let all = self.outputs(x);
        for (k, &i) in self.observe.iter().enumerate() {
            y[k] = all[i];
        }
    }
    fn process_noise(&self, dt: f64) -> DMat {
        let n = self.sys.r;
        DMat::diag(&(0..n).map(|i| self.q.get(i).copied().unwrap_or(0.0) * dt).collect::<Vec<f64>>())
    }
}

fn mat(rows: &[Vec<f64>], what: &str) -> Result<DMat, String> {
    DMat::from_rows(rows).map_err(|e| format!("model '{what}': {e}"))
}

/// The ROM of a `rom` model description.
pub fn load_rom(file: &str, data: Option<&serde_json::Value>) -> Result<ReducedSystem, String> {
    let rf = match data {
        Some(v) => serde_json::from_value::<RomFile>(v.clone()).map_err(|e| format!("embedded ROM: {e}"))?,
        None if !file.trim().is_empty() => read_gz_json(&crate::rom::block::resolve_rom_path(file)?)?,
        None => return Err("a 'rom' model needs 'file' or 'data'".into()),
    };
    match rf {
        RomFile::System(s) => Ok(s),
        RomFile::Field(_) | RomFile::Pino(_) => {
            Err("the ROM is a field/PINO ROM; the filter needs a reduced dynamical system".into())
        }
    }
}

/// What [`build`] returns: the filter, the state names, and for a ROM model the names and units of its outputs
/// (published as estimates as well) with the model to evaluate them.
pub struct Built {
    pub filter: Box<dyn Filter>,
    pub state_names: Vec<String>,
    pub rom_outputs: Vec<(String, String)>,
    pub rom: Option<std::sync::Arc<RomModel>>,
    pub nu: usize,
}

/// Wraps a shared ROM model so that the filter owns a `Box<dyn StateModel>` and the readout can still evaluate it.
struct Shared(std::sync::Arc<RomModel>);

impl StateModel for Shared {
    fn nx(&self) -> usize {
        self.0.nx()
    }
    fn ny(&self) -> usize {
        self.0.ny()
    }
    fn step(&self, x: &mut [f64], u: &[f64], t: f64, dt: f64) {
        self.0.step(x, u, t, dt)
    }
    fn observe(&self, x: &[f64], y: &mut [f64]) {
        self.0.observe(x, y)
    }
    fn process_noise(&self, dt: f64) -> DMat {
        self.0.process_noise(dt)
    }
}

/// Builds the filter of a configuration (the channel names are bound by the caller).
pub fn build(cfg: &AssimConfig) -> Result<Built, String> {
    let ny = cfg.measured.len();
    if ny == 0 {
        return Err("no measured channels ('measured')".into());
    }
    if cfg.r.len() != ny {
        return Err(format!("{ny} measured channels but {} variances in 'r'", cfg.r.len()));
    }
    let kind = cfg.filter.trim().to_ascii_lowercase();
    let (model, x0_default, nu, rom): (Box<dyn StateModel>, Vec<f64>, usize, Option<std::sync::Arc<RomModel>>) =
        match &cfg.model {
            ModelConfig::Linear { f, g, h, dt } => {
                let f = mat(f, "f")?;
                let n = f.rows;
                if f.cols != n {
                    return Err("model 'f' must be square".into());
                }
                let g = if g.is_empty() { DMat::zeros(n, 0) } else { mat(g, "g")? };
                let h = mat(h, "h")?;
                if g.rows != n || h.cols != n {
                    return Err(format!("model 'g' needs {n} rows and 'h' {n} columns"));
                }
                let q = DMat::diag(&(0..n).map(|i| cfg.q.get(i).copied().unwrap_or(0.0) * dt).collect::<Vec<f64>>());
                let lm = LinearModel { f, g: g.clone(), h, q, dt_model: *dt };
                if kind == "kf" {
                    let x0 = if cfg.x0.is_empty() { vec![0.0; n] } else { cfg.x0.clone() };
                    let p0 = p0_of(cfg, n)?;
                    check_ny(&lm, ny)?;
                    let k = Kalman::new(lm, x0, p0)?;
                    return Ok(Built {
                        filter: Box::new(k),
                        state_names: names_of(cfg, n),
                        rom_outputs: vec![],
                        rom: None,
                        nu: g.cols,
                    });
                }
                (Box::new(lm), vec![0.0; n], g.cols, None)
            }
            ModelConfig::Rom { file, data, observe } => {
                if kind == "kf" {
                    return Err(
                        "the plain Kalman filter takes a 'linear' model; use ukf, enkf or etkf with a ROM".into()
                    );
                }
                let sys = load_rom(file, data.as_ref())?;
                let x0 = sys.x0.clone();
                let nu = sys.m;
                let rm = std::sync::Arc::new(RomModel::new(sys, observe.clone(), cfg.q.clone())?);
                (Box::new(Shared(rm.clone())), x0, nu, Some(rm))
            }
        };
    let n = model.nx();
    if model.ny() != ny {
        return Err(format!("the model has {} measurements, 'measured' lists {ny}", model.ny()));
    }
    if !cfg.inputs.is_empty() && cfg.inputs.len() != nu {
        return Err(format!("the model has {nu} inputs, 'inputs' lists {}", cfg.inputs.len()));
    }
    let x0 = if cfg.x0.is_empty() { x0_default } else { cfg.x0.clone() };
    if x0.len() != n {
        return Err(format!("'x0' has {} values for {n} states", x0.len()));
    }
    let p0 = p0_of(cfg, n)?;
    let filter: Box<dyn Filter> = match kind.as_str() {
        "ukf" => Box::new(Ukf::new(model, x0, p0, UkfOptions::default())?),
        "enkf" | "etkf" => {
            let opts = EnKfOptions {
                n_ens: cfg.n_ens.unwrap_or(64).max(2),
                variant: if kind == "etkf" { EnKfVariant::Etkf } else { EnKfVariant::Stochastic },
                inflation: cfg.inflation.unwrap_or(1.0).max(1.0),
                seed: cfg.seed.unwrap_or(1),
                localization: None,
            };
            Box::new(EnKf::new(model, &x0, &p0, opts)?)
        }
        other => return Err(format!("unknown filter '{other}' (kf, enkf, etkf, ukf)")),
    };
    let rom_outputs = rom
        .as_ref()
        .map(|r| {
            (0..r.sys.outputs.c.rows)
                .map(|i| {
                    (
                        r.sys.outputs.names.get(i).cloned().unwrap_or_else(|| format!("y{}", i + 1)),
                        r.sys.outputs.units.get(i).cloned().unwrap_or_default(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Built { filter, state_names: names_of(cfg, n), rom_outputs, rom, nu })
}

fn check_ny(m: &LinearModel, ny: usize) -> Result<(), String> {
    if m.h.rows != ny {
        return Err(format!("the model has {} measurements ('h' rows), 'measured' lists {ny}", m.h.rows));
    }
    Ok(())
}

fn p0_of(cfg: &AssimConfig, n: usize) -> Result<DMat, String> {
    if cfg.p0.is_empty() {
        return Ok(DMat::identity(n));
    }
    if cfg.p0.len() != n || cfg.p0.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err(format!("'p0' needs {n} positive variances"));
    }
    Ok(DMat::diag(&cfg.p0))
}

fn names_of(cfg: &AssimConfig, n: usize) -> Vec<String> {
    (0..n)
        .map(|i| cfg.names.get(i).cloned().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| format!("x{}", i + 1)))
        .collect()
}

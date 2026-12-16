//! Typed hooks on top of [`UserModule`]: what the model layers call.
//!
//! | hook | ABI entry | used by |
//! |---|---|---|
//! | [`CtlWasmBlock`] | `omp_step` | the `ctl_wasm` control block of the signal graph |
//! | [`PropertyHook`] | `omp_property` | scalar material properties (a `PropLaw` that names a module) |
//! | [`HtcHook`], [`FrictionHook`] | `omp_htc`, `omp_friction` | 1D pipe heat transfer and friction correlations |
//! | [`SourceHook`] | `omp_source` | source terms |
//! | [`KpiHook`] | `omp_kpi` | custom KPIs of result channels |
//!
//! Every hook checks that the result is finite, so a faulty module cannot inject NaN into a solver.

use super::{Entry, Limits, UserCodeError, UserModule, get_cached};
use crate::materials::MaterialState;
use std::sync::{Arc, Mutex};

/// Most wired inputs and outputs of a `ctl_wasm` block.
pub const CTL_WASM_PORTS: usize = 6;

/// Parses a parameter list: numbers separated by commas, semicolons or white space.
pub fn parse_params(text: &str) -> Result<Vec<f64>, String> {
    text.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().map_err(|_| format!("'{t}' is not a number in the parameter list '{text}'")))
        .collect()
}

fn scalar(module: &UserModule, entry: Entry, input: &[f64]) -> Result<f64, UserCodeError> {
    let v = module.call(entry, input, 1)?[0];
    if v.is_finite() {
        Ok(v)
    } else {
        Err(UserCodeError::NonFinite { module: module.name().to_string(), entry: entry.symbol() })
    }
}

fn require(module: UserModule, entry: Entry) -> Result<UserModule, UserCodeError> {
    if module.supports(entry) {
        Ok(module)
    } else {
        Err(UserCodeError::Missing { module: module.name().to_string(), entry: entry.symbol() })
    }
}

// ------------------------------------------------------------------------------------------------ control block

struct BlockState {
    y: Vec<f64>,
    error: Option<String>,
}

/// The module of a `ctl_wasm` block (cloning shares the instance). Inputs `u1..un` of the wired signals go to
/// `omp_step` as `[t, dt, u1 .. un]`, the outputs `y1..ym` come back. Like the FMU block, a block that failed holds
/// its last outputs and reports the error once through [`CtlWasmBlock::take_error`].
#[derive(Clone)]
pub struct CtlWasmBlock {
    module: UserModule,
    state: Arc<Mutex<BlockState>>,
    pub n_in: usize,
    pub n_out: usize,
}

impl std::fmt::Debug for CtlWasmBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CtlWasmBlock")
            .field("module", &self.module)
            .field("inputs", &self.n_in)
            .field("outputs", &self.n_out)
            .finish()
    }
}

impl CtlWasmBlock {
    /// Loads a fresh instance of `source` (see [`UserModule::load`]), calls `omp_init` with `params` (a list of numbers,
    /// see [`parse_params`]) and checks that the module exports `omp_step`.
    pub fn new(source: &str, params: &str, n_in: usize, n_out: usize, limits: &Limits) -> Result<CtlWasmBlock, String> {
        if n_in > CTL_WASM_PORTS || n_out > CTL_WASM_PORTS || n_out == 0 {
            return Err(format!("a ctl_wasm block has 0 to {CTL_WASM_PORTS} inputs and 1 to {CTL_WASM_PORTS} outputs"));
        }
        let p = parse_params(params)?;
        let module = UserModule::load(source, limits).map_err(|e| e.to_string())?;
        let module = require(module, Entry::Step).map_err(|e| e.to_string())?;
        module.init(&p).map_err(|e| e.to_string())?;
        Ok(CtlWasmBlock {
            module,
            state: Arc::new(Mutex::new(BlockState { y: vec![0.0; n_out], error: None })),
            n_in,
            n_out,
        })
    }

    /// Advances the block one sample: time `t` [s], step `dt` [s], wired inputs `u`. Returns the outputs.
    pub fn step(&self, t: f64, dt: f64, u: &[f64]) -> Vec<f64> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.error.is_some() {
            return g.y.clone();
        }
        let mut input = Vec::with_capacity(2 + self.n_in);
        input.push(t);
        input.push(dt);
        for k in 0..self.n_in {
            input.push(u.get(k).copied().unwrap_or(0.0));
        }
        match self.module.call(Entry::Step, &input, self.n_out) {
            Ok(y) if y.iter().all(|v| v.is_finite()) => g.y = y,
            Ok(_) => {
                g.error = Some(
                    UserCodeError::NonFinite { module: self.module.name().to_string(), entry: "omp_step" }.to_string(),
                )
            }
            Err(e) => g.error = Some(e.to_string()),
        }
        g.y.clone()
    }

    /// The error of the module since the last call (the block then holds its outputs).
    pub fn take_error(&self) -> Option<String> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).error.take()
    }

    pub fn module(&self) -> &UserModule {
        &self.module
    }
}

// ------------------------------------------------------------------------------------------------ material property

/// A scalar material property given by a module (`omp_property`).
#[derive(Clone, Debug)]
pub struct PropertyHook {
    module: UserModule,
}

impl PropertyHook {
    /// `spec`: module (see [`UserModule::load`]); `params` go to `omp_init`. The module is cached.
    pub fn new(spec: &str, params: &[f64]) -> Result<PropertyHook, UserCodeError> {
        Ok(PropertyHook { module: require(get_cached(spec, params)?, Entry::Property)? })
    }

    /// Value of the property at `state`: the module gets `[T, freq, H, strain, strain_rate, wavelength_nm]`.
    pub fn eval(&self, state: &MaterialState) -> Result<f64, UserCodeError> {
        scalar(
            &self.module,
            Entry::Property,
            &[state.t, state.freq, state.h_field, state.strain, state.strain_rate, state.wavelength_nm],
        )
    }
}

// ------------------------------------------------------------------------------------------------ 1D correlations

/// Heat transfer coefficient correlation of a pipe (`omp_htc`).
#[derive(Clone, Debug)]
pub struct HtcHook {
    module: UserModule,
}

impl HtcHook {
    pub fn new(spec: &str, params: &[f64]) -> Result<HtcHook, UserCodeError> {
        Ok(HtcHook { module: require(get_cached(spec, params)?, Entry::Htc)? })
    }

    /// Heat transfer coefficient h [W/(m²·K)] at Reynolds number `re`, Prandtl number `pr`, fluid conductivity `k`
    /// [W/(m·K)], hydraulic diameter `d` [m], length over diameter `l_over_d` and viscosity ratio `mu_ratio` = μ_bulk / μ_wall.
    pub fn h(&self, re: f64, pr: f64, k: f64, d: f64, l_over_d: f64, mu_ratio: f64) -> Result<f64, UserCodeError> {
        scalar(&self.module, Entry::Htc, &[re, pr, k, d, l_over_d, mu_ratio])
    }
}

/// Darcy friction factor correlation of a pipe (`omp_friction`).
#[derive(Clone, Debug)]
pub struct FrictionHook {
    module: UserModule,
}

impl FrictionHook {
    pub fn new(spec: &str, params: &[f64]) -> Result<FrictionHook, UserCodeError> {
        Ok(FrictionHook { module: require(get_cached(spec, params)?, Entry::Friction)? })
    }

    /// Darcy friction factor f at Reynolds number `re` and relative roughness `rr` = ε/D.
    pub fn f(&self, re: f64, rr: f64) -> Result<f64, UserCodeError> {
        scalar(&self.module, Entry::Friction, &[re, rr])
    }
}

// ------------------------------------------------------------------------------------------------ source and KPI

/// A source term given by a module (`omp_source`).
#[derive(Clone, Debug)]
pub struct SourceHook {
    module: UserModule,
}

impl SourceHook {
    pub fn new(spec: &str, params: &[f64]) -> Result<SourceHook, UserCodeError> {
        Ok(SourceHook { module: require(get_cached(spec, params)?, Entry::Source)? })
    }

    /// Source at time `t` [s], position `x` [m] and state variable `phi` (temperature [K] for heat sources).
    pub fn eval(&self, t: f64, x: [f64; 3], phi: f64) -> Result<f64, UserCodeError> {
        scalar(&self.module, Entry::Source, &[t, x[0], x[1], x[2], phi])
    }
}

/// A custom KPI of a result channel (`omp_kpi`).
#[derive(Clone, Debug)]
pub struct KpiHook {
    module: UserModule,
}

impl KpiHook {
    pub fn new(spec: &str, params: &[f64]) -> Result<KpiHook, UserCodeError> {
        Ok(KpiHook { module: require(get_cached(spec, params)?, Entry::Kpi)? })
    }

    /// The KPI of the series `y(t)`: the module gets `[n, t_0 .. t_n-1, y_0 .. y_n-1]`.
    pub fn eval(&self, t: &[f64], y: &[f64]) -> Result<f64, UserCodeError> {
        if t.len() != y.len() {
            return Err(UserCodeError::Io {
                module: self.module.name().to_string(),
                entry: "omp_kpi",
                msg: format!("{} times but {} values", t.len(), y.len()),
            });
        }
        let mut input = Vec::with_capacity(1 + 2 * t.len());
        input.push(t.len() as f64);
        input.extend_from_slice(t);
        input.extend_from_slice(y);
        scalar(&self.module, Entry::Kpi, &input)
    }
}

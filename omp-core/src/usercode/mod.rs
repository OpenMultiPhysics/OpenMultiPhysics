//! User code: sandboxed WebAssembly and native C-ABI plugins that extend the solvers without recompiling.
//!
//! A *user-code module* exports a small function table (the plugin ABI, version [`ABI_VERSION`]). The same table is
//! served by two backends:
//!
//! * **WebAssembly** (default, sandboxed): run by the pure-Rust `wasmi` interpreter. The module gets no host
//!   functions at all (no WASI: no files, network, clock or environment), a linear-memory limit and a *fuel* budget per
//!   call. Fuel is the deterministic time limit: every executed instruction consumes it, a runaway loop ends with
//!   [`UserCodeError::OutOfFuel`] instead of hanging the run, and the same model always stops at the same instruction.
//! * **Native** (opt-in, not sandboxed): a shared library (`.so` / `.dylib` / `.dll`) loaded with `libloading` that
//!   exports the same entry points with C pointers. It runs with the privileges of the process, so it is only loaded
//!   when [`Limits::allow_native`] is set (environment variable `OMP_ALLOW_NATIVE_USERCODE=1`). Use it for trusted,
//!   performance-critical code; the fuel and memory limits do not apply.
//!
//! # Plugin ABI, version 1
//!
//! Every entry point takes two `f64` slices and returns a status (0 = success, anything else is reported as
//! [`UserCodeError::Guest`]):
//!
//! ```text
//! i32 omp_<entry>(in_ptr, in_len, out_ptr, out_len)      // lengths in f64 elements
//! ```
//!
//! Required exports of a WebAssembly module:
//!
//! | export | signature | meaning |
//! |---|---|---|
//! | `memory` | linear memory | the module's memory (exactly one) |
//! | `omp_abi_version` | `() -> i32` | must return [`ABI_VERSION`] |
//! | `omp_alloc` | `(n_f64: i32) -> i32` | byte address (8-aligned) of a region for `n_f64` doubles, valid until the next `omp_alloc`; 0 = refuse. The host calls it once per call and puts the input slice first, the output slice right behind it |
//!
//! A native library does not export `omp_alloc` (the host owns the buffers) and the pointers are real `double *`.
//!
//! Optional entry points; a module exports the ones it implements, state lives in the module (globals / memory) and
//! persists between calls of one instance:
//!
//! | export | `in` | `out` | hook |
//! |---|---|---|---|
//! | `omp_init` | parameters (any number) | – | called once after loading with the block / law parameters |
//! | `omp_step` | `[t, dt, u1 .. un]` | `[y1 .. ym]` | `ctl_wasm` control block, once per signal-graph sample |
//! | `omp_property` | `[T, freq, H, strain, strain_rate, wavelength_nm]` | `[value]` | scalar material property of a `MaterialDef` |
//! | `omp_htc` | `[Re, Pr, k_fluid, D, L/D, mu_ratio]` | `[h]` | heat transfer coefficient correlation of a 1D pipe, W/(m²·K) |
//! | `omp_friction` | `[Re, rel_roughness]` | `[f]` | Darcy friction factor of a 1D pipe |
//! | `omp_source` | `[t, x, y, z, T]` | `[S]` | source term (volumetric or lumped, units of the model) |
//! | `omp_kpi` | `[n, t_0 .. t_n-1, y_0 .. y_n-1]` | `[value]` | custom KPI of a result channel |
//!
//! All quantities are SI. Inputs and outputs are plain doubles, so the ABI never changes with the host's types; new
//! hooks are new exports, new trailing inputs are appended, and `ABI_VERSION` is bumped only for incompatible changes.
//!
//! # Safety model of the WebAssembly backend
//!
//! * no imports: a module that imports anything (WASI, `env`, ...) is rejected when it is loaded;
//! * fuel per call ([`Limits::fuel_per_call`]) and an optional total budget over the lifetime of the instance
//!   ([`Limits::total_fuel`]);
//! * memory: the linear memory (and tables) cannot grow beyond [`Limits::memory_bytes`], a larger initial memory is
//!   rejected; at most [`Limits::max_io`] doubles cross the boundary per call;
//! * traps (out-of-bounds access, division by zero, `unreachable`, stack overflow) become errors, never panics;
//! * every instance has its own store, so cases that run in parallel do not share state.
//!
//! The guest-side SDK (a Rust `no_std` template and a C header) is in `omp/src/usercode/sdk`, example modules written
//! as WAT text (no toolchain needed) are built in as `builtin:pi` and `builtin:physics`.

mod hooks;
mod module;
mod native;
mod registry;
mod wasm;

pub use hooks::{CTL_WASM_PORTS, CtlWasmBlock, FrictionHook, HtcHook, KpiHook, PropertyHook, SourceHook, parse_params};
pub use module::{BUILTIN_MODULES, UserModule, builtin_source};
pub use registry::{clear_registry, get_cached};

use std::fmt;

/// Version of the plugin ABI described in the module documentation.
pub const ABI_VERSION: i32 = 1;

/// Environment variable that allows loading native (unsandboxed) plugins.
pub const ALLOW_NATIVE_ENV: &str = "OMP_ALLOW_NATIVE_USERCODE";

/// Folder searched for relative module paths after the working folder.
pub const USERCODE_DIR_ENV: &str = "OMP_USERCODE_DIR";

/// Entry points of the plugin ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Entry {
    Init,
    Step,
    Property,
    Htc,
    Friction,
    Source,
    Kpi,
}

impl Entry {
    pub const ALL: [Entry; 7] =
        [Entry::Init, Entry::Step, Entry::Property, Entry::Htc, Entry::Friction, Entry::Source, Entry::Kpi];

    /// Name of the exported function.
    pub fn symbol(self) -> &'static str {
        match self {
            Entry::Init => "omp_init",
            Entry::Step => "omp_step",
            Entry::Property => "omp_property",
            Entry::Htc => "omp_htc",
            Entry::Friction => "omp_friction",
            Entry::Source => "omp_source",
            Entry::Kpi => "omp_kpi",
        }
    }
}

/// Resource limits of one user-code instance.
#[derive(Clone, Debug, PartialEq)]
pub struct Limits {
    /// Fuel (about one per executed instruction) available to one call of an entry point. 0 is not useful.
    pub fuel_per_call: u64,
    /// Fuel the instance may use in total over all calls (`None`: unlimited).
    pub total_fuel: Option<u64>,
    /// Largest linear memory of a module [bytes].
    pub memory_bytes: usize,
    /// Most doubles (inputs plus outputs) per call.
    pub max_io: usize,
    /// Allow native plugins (default: environment variable `OMP_ALLOW_NATIVE_USERCODE` is `1` / `true`).
    pub allow_native: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            fuel_per_call: 10_000_000,
            total_fuel: None,
            memory_bytes: 16 << 20,
            max_io: 1 << 20,
            allow_native: std::env::var(ALLOW_NATIVE_ENV)
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
        }
    }
}

/// What can go wrong when loading or calling user code. The messages name the module and the entry point.
#[derive(Clone, Debug, PartialEq)]
pub enum UserCodeError {
    /// The module could not be read, compiled, instantiated or violates the ABI.
    Load { module: String, msg: String },
    /// The module does not export the entry point.
    Missing { module: String, entry: &'static str },
    /// The call used up its fuel.
    OutOfFuel { module: String, entry: &'static str, fuel: u64 },
    /// The instance used up its total fuel budget in earlier calls.
    BudgetExhausted { module: String, total: u64 },
    /// The module trapped (out-of-bounds access, `unreachable`, stack overflow, ...).
    Trap { module: String, entry: &'static str, msg: String },
    /// The entry point returned a non-zero status.
    Guest { module: String, entry: &'static str, status: i32 },
    /// The call exchanged data the ABI does not allow (sizes, pointers).
    Io { module: String, entry: &'static str, msg: String },
    /// The entry point returned NaN or infinity.
    NonFinite { module: String, entry: &'static str },
    /// Native plugins are not enabled.
    NativeDisabled { module: String },
}

impl fmt::Display for UserCodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UserCodeError::Load { module, msg } => write!(f, "user code '{module}': {msg}"),
            UserCodeError::Missing { module, entry } => write!(f, "user code '{module}' does not export '{entry}'"),
            UserCodeError::OutOfFuel { module, entry, fuel } => {
                write!(
                    f,
                    "user code '{module}': fuel exhausted in {entry} (limit {fuel} per call); the module runs too long or loops"
                )
            }
            UserCodeError::BudgetExhausted { module, total } => {
                write!(f, "user code '{module}': total fuel budget of {total} used up")
            }
            UserCodeError::Trap { module, entry, msg } => write!(f, "user code '{module}': trap in {entry}: {msg}"),
            UserCodeError::Guest { module, entry, status } => {
                write!(f, "user code '{module}': {entry} returned status {status}")
            }
            UserCodeError::Io { module, entry, msg } => write!(f, "user code '{module}': {entry}: {msg}"),
            UserCodeError::NonFinite { module, entry } => {
                write!(f, "user code '{module}': {entry} returned a non-finite value")
            }
            UserCodeError::NativeDisabled { module } => write!(
                f,
                "user code '{module}' is a native plugin; native plugins are not sandboxed and are only loaded when {ALLOW_NATIVE_ENV}=1"
            ),
        }
    }
}

impl std::error::Error for UserCodeError {}

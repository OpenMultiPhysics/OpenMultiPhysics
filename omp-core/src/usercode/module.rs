//! [`UserModule`]: one loaded plugin instance (WebAssembly or native) behind a common call interface.

use super::native::NativeBackend;
use super::wasm::WasmBackend;
use super::{Entry, Limits, USERCODE_DIR_ENV, UserCodeError};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Example modules that are part of the program, written as WAT text (no toolchain needed). Use them as
/// `builtin:<name>`.
///
/// * `pi`: discrete PI controller (`omp_init` `[kp, ki, u_min, u_max]`, `omp_step`) equal to the native gain-scheduled
///   PID with constant gains and no derivative term;
/// * `physics`: Arrhenius property law, Dittus-Boelter `h`, Blasius / laminar friction factor, Gaussian source and an RMS
///   KPI (see the header of `examples/physics.wat`).
pub const BUILTIN_MODULES: &[(&str, &str)] =
    &[("pi", include_str!("examples/pi.wat")), ("physics", include_str!("examples/physics.wat"))];

/// WAT source of the built-in module `name` (without the `builtin:` prefix).
pub fn builtin_source(name: &str) -> Option<&'static str> {
    BUILTIN_MODULES.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

enum Backend {
    Wasm(WasmBackend),
    Native(NativeBackend),
}

/// A loaded user-code module. Cloning shares the instance (and so its state); load again for a fresh instance.
#[derive(Clone)]
pub struct UserModule {
    name: String,
    sandboxed: bool,
    inner: Arc<Mutex<Backend>>,
}

impl std::fmt::Debug for UserModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UserModule").field("name", &self.name).field("sandboxed", &self.sandboxed).finish()
    }
}

fn resolve_path(spec: &str) -> Result<PathBuf, String> {
    let p = Path::new(spec);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if p.is_relative()
        && let Ok(dir) = std::env::var(USERCODE_DIR_ENV)
    {
        let q = Path::new(&dir).join(p);
        if q.is_file() {
            return Ok(q);
        }
    }
    Err(format!("module file '{spec}' not found (looked in the working folder and in {USERCODE_DIR_ENV})"))
}

impl UserModule {
    /// Loads a module from a specification:
    ///
    /// * `builtin:<name>`: one of [`BUILTIN_MODULES`];
    /// * text that starts with `(module`: WAT source given inline;
    /// * a path ending in `.wasm` or `.wat`: WebAssembly (sandboxed);
    /// * a path ending in `.so`, `.dylib` or `.dll`: native plugin (needs [`Limits::allow_native`]).
    pub fn load(spec: &str, limits: &Limits) -> Result<UserModule, UserCodeError> {
        let s = spec.trim();
        if let Some(name) = s.strip_prefix("builtin:") {
            let src = builtin_source(name.trim()).ok_or_else(|| UserCodeError::Load {
                module: s.to_string(),
                msg: format!(
                    "unknown built-in module; available: {}",
                    BUILTIN_MODULES.iter().map(|(n, _)| format!("builtin:{n}")).collect::<Vec<_>>().join(", ")
                ),
            })?;
            return UserModule::from_wasm(s, src.as_bytes(), limits);
        }
        if s.starts_with("(module") {
            return UserModule::from_wasm("inline", s.as_bytes(), limits);
        }
        if s.is_empty() {
            return Err(UserCodeError::Load { module: String::new(), msg: "no module given".into() });
        }
        let path = resolve_path(s).map_err(|msg| UserCodeError::Load { module: s.to_string(), msg })?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "wasm" | "wat" => {
                let bytes = std::fs::read(&path).map_err(|e| UserCodeError::Load {
                    module: s.to_string(),
                    msg: format!("cannot read '{}': {e}", path.display()),
                })?;
                UserModule::from_wasm(s, &bytes, limits)
            }
            "so" | "dylib" | "dll" => UserModule::from_native(s, &path, limits),
            _ => Err(UserCodeError::Load {
                module: s.to_string(),
                msg: "unknown module type: expected .wasm, .wat, .so, .dylib or .dll".into(),
            }),
        }
    }

    /// Instantiates a WebAssembly module (binary, or WAT text) in the sandbox.
    pub fn from_wasm(name: &str, bytes: &[u8], limits: &Limits) -> Result<UserModule, UserCodeError> {
        let b = WasmBackend::load(name, bytes, limits)?;
        Ok(UserModule { name: name.to_string(), sandboxed: true, inner: Arc::new(Mutex::new(Backend::Wasm(b))) })
    }

    /// Loads a native plugin. Fails with [`UserCodeError::NativeDisabled`] unless `limits.allow_native` is set.
    pub fn from_native(name: &str, path: &Path, limits: &Limits) -> Result<UserModule, UserCodeError> {
        let b = NativeBackend::load(name, path, limits)?;
        Ok(UserModule { name: name.to_string(), sandboxed: false, inner: Arc::new(Mutex::new(Backend::Native(b))) })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// `true` for WebAssembly modules (limits enforced), `false` for native plugins.
    pub fn is_sandboxed(&self) -> bool {
        self.sandboxed
    }

    /// Whether the module exports `entry`.
    pub fn supports(&self, entry: Entry) -> bool {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            Backend::Wasm(w) => w.supports(entry),
            Backend::Native(n) => n.supports(entry),
        }
    }

    /// Fuel the instance has used so far (0 for native plugins).
    pub fn fuel_used(&self) -> u64 {
        match &*self.inner.lock().unwrap_or_else(|e| e.into_inner()) {
            Backend::Wasm(w) => w.fuel_used(),
            Backend::Native(_) => 0,
        }
    }

    /// Calls `entry` with the input slice and returns `n_out` doubles.
    pub fn call(&self, entry: Entry, input: &[f64], n_out: usize) -> Result<Vec<f64>, UserCodeError> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let supported = match &*g {
            Backend::Wasm(w) => w.supports(entry),
            Backend::Native(n) => n.supports(entry),
        };
        if !supported {
            return Err(UserCodeError::Missing { module: self.name.clone(), entry: entry.symbol() });
        }
        match &mut *g {
            Backend::Wasm(w) => w.call(entry, input, n_out),
            Backend::Native(n) => n.call(entry, input, n_out),
        }
    }

    /// Calls `omp_init` with the parameters when the module has one; errors when parameters are given but there is none.
    pub fn init(&self, params: &[f64]) -> Result<(), UserCodeError> {
        if self.supports(Entry::Init) {
            self.call(Entry::Init, params, 0).map(|_| ())
        } else if params.is_empty() {
            Ok(())
        } else {
            Err(UserCodeError::Load {
                module: self.name.clone(),
                msg: "parameters given but the module has no 'omp_init'".into(),
            })
        }
    }
}

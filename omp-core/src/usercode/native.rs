//! Native backend: a shared library with the plugin entry points as C functions. Not sandboxed.

use super::{ABI_VERSION, Entry, Limits, UserCodeError};
use libloading::Library;
use std::collections::HashMap;
use std::path::Path;

type EntryFn = unsafe extern "C" fn(*const f64, i32, *mut f64, i32) -> i32;
type VersionFn = unsafe extern "C" fn() -> i32;

pub(super) struct NativeBackend {
    name: String,
    funcs: HashMap<Entry, EntryFn>,
    max_io: usize,
    // keeps the code of `funcs` mapped; declared last so it is dropped after them
    _lib: Library,
}

impl NativeBackend {
    pub(super) fn load(name: &str, path: &Path, limits: &Limits) -> Result<NativeBackend, UserCodeError> {
        let fail = |msg: String| UserCodeError::Load { module: name.to_string(), msg };
        if !limits.allow_native {
            return Err(UserCodeError::NativeDisabled { module: name.to_string() });
        }
        // SAFETY: loading a library runs its initializers; native plugins are trusted code and only loaded on request.
        let lib = unsafe { crate::fmu_import::open_shared_library(path) }
            .map_err(|e| fail(format!("cannot load '{}': {e}", path.display())))?;
        // SAFETY: the symbol types are the documented plugin ABI; a library that exports a different signature under
        // these names violates the ABI.
        let version = unsafe { lib.get::<VersionFn>(b"omp_abi_version\0") }
            .map(|s| *s)
            .map_err(|_| fail("missing export 'omp_abi_version' (int (*)(void))".into()))?;
        // SAFETY: see above.
        let v = unsafe { version() };
        if v != ABI_VERSION {
            return Err(fail(format!("ABI version {v}, this build supports version {ABI_VERSION}")));
        }
        let mut funcs = HashMap::new();
        for entry in Entry::ALL {
            let mut sym = entry.symbol().as_bytes().to_vec();
            sym.push(0);
            // SAFETY: see above.
            if let Ok(f) = unsafe { lib.get::<EntryFn>(&sym) } {
                funcs.insert(entry, *f);
            }
        }
        Ok(NativeBackend { name: name.to_string(), funcs, max_io: limits.max_io, _lib: lib })
    }

    pub(super) fn supports(&self, entry: Entry) -> bool {
        self.funcs.contains_key(&entry)
    }

    pub(super) fn call(&mut self, entry: Entry, input: &[f64], n_out: usize) -> Result<Vec<f64>, UserCodeError> {
        let total = input.len() + n_out;
        if total > self.max_io {
            return Err(UserCodeError::Io {
                module: self.name.clone(),
                entry: entry.symbol(),
                msg: format!("{total} values exceed the limit of {} per call", self.max_io),
            });
        }
        let f = *self
            .funcs
            .get(&entry)
            .ok_or_else(|| UserCodeError::Missing { module: self.name.clone(), entry: entry.symbol() })?;
        let mut out = vec![0.0f64; n_out];
        // SAFETY: the buffers are valid for the lengths passed; the plugin is trusted (see the module documentation).
        let status = unsafe { f(input.as_ptr(), input.len() as i32, out.as_mut_ptr(), n_out as i32) };
        if status != 0 {
            return Err(UserCodeError::Guest { module: self.name.clone(), entry: entry.symbol(), status });
        }
        Ok(out)
    }
}

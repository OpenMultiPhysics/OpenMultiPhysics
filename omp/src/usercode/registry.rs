//! Process-wide cache of stateless user-code modules (material laws, correlations, sources, KPIs).
//!
//! Stateful modules (`ctl_wasm` blocks) are not cached: each block loads its own instance so that parallel cases
//! never share state.

use super::{Limits, UserCodeError, UserModule};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn registry() -> &'static Mutex<HashMap<String, UserModule>> {
    static REG: OnceLock<Mutex<HashMap<String, UserModule>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The module `spec` (see [`UserModule::load`]) initialised with `params` through `omp_init`, loaded once per
/// `(spec, params)` and shared afterwards. For stateless hooks only: calls of the hooks are serialised by the module.
pub fn get_cached(spec: &str, params: &[f64]) -> Result<UserModule, UserCodeError> {
    let key = format!("{}|{:?}", spec.trim(), params);
    if let Some(m) = registry().lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(m.clone());
    }
    let m = UserModule::load(spec, &Limits::default())?;
    m.init(params)?;
    registry().lock().unwrap_or_else(|e| e.into_inner()).insert(key, m.clone());
    Ok(m)
}

/// Drops all cached modules (after a module file changed on disk).
pub fn clear_registry() {
    registry().lock().unwrap_or_else(|e| e.into_inner()).clear();
}

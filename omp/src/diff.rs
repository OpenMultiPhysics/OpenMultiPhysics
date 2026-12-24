//! Git-native semantic model and KPI diff for OpenMultiPhysics (re-exported from `omp_core::diff`).

pub use omp_core::diff::*;

/// Loads a diff target (demo id/index or file path) after ensuring runtime hooks are registered.
pub fn load_target(spec: &str) -> Result<LoadedTarget, String> {
    crate::init_runtime();
    omp_core::diff::load_target(spec)
}

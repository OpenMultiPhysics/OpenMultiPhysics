//! Lightweight runtime hooks registered by `omp-demos` and `omp` so `omp-core` and `omp-render`
//! can resolve built-in examples or USDZ scene exports without a compile-time dependency cycle.

use crate::library::Physics;
use crate::model::Project;
use crate::run::CaseResult;
use serde_json::Value;
use std::sync::OnceLock;

/// Demo lookup callbacks registered by `omp-demos`.
pub struct DemoProvider {
    pub build_by_id_or_index: fn(&str) -> Result<Project, String>,
    pub list_examples_json: fn(Option<&str>, Option<&str>, Option<Physics>) -> Vec<Value>,
    pub example_meta: fn(&str) -> Option<(usize, &'static str, &'static str, &'static str)>,
}

static DEMO_PROVIDER: OnceLock<DemoProvider> = OnceLock::new();

pub fn register_demo_provider(provider: DemoProvider) {
    let _ = DEMO_PROVIDER.set(provider);
}

pub fn build_demo(id_or_index: &str) -> Result<Project, String> {
    let p = DEMO_PROVIDER
        .get()
        .ok_or_else(|| format!("built-in example registry not initialized (requested '{id_or_index}')"))?;
    (p.build_by_id_or_index)(id_or_index)
}

pub fn list_examples_json(q: Option<&str>, dim: Option<&str>, physics: Option<Physics>) -> Vec<Value> {
    DEMO_PROVIDER
        .get()
        .map(|p| (p.list_examples_json)(q, dim, physics))
        .unwrap_or_default()
}

pub fn example_meta(id_or_index: &str) -> Option<(usize, &'static str, &'static str, &'static str)> {
    DEMO_PROVIDER.get().and_then(|p| (p.example_meta)(id_or_index))
}

/// Optional USDZ export hooks registered by `omp` (uses `omp::usd_export` + `omp_render`).
pub struct UsdzHooks {
    pub scene_export: fn(&Project, &CaseResult) -> Result<(usize, Vec<String>, Vec<(String, Vec<u8>)>), String>,
    pub physics_usda: fn(&Project) -> Result<String, String>,
}

static USDZ_HOOKS: OnceLock<UsdzHooks> = OnceLock::new();

pub fn register_usdz_hooks(hooks: UsdzHooks) {
    let _ = USDZ_HOOKS.set(hooks);
}

pub fn run_usdz_scene_hook(project: &Project, res: &CaseResult) -> Option<Result<(usize, Vec<String>, Vec<(String, Vec<u8>)>), String>> {
    USDZ_HOOKS.get().map(|h| (h.scene_export)(project, res))
}

pub fn run_usdz_physics_usda(project: &Project) -> Result<String, String> {
    let h = USDZ_HOOKS.get().ok_or_else(|| "USDZ export hooks not registered (headless core)".to_string())?;
    (h.physics_usda)(project)
}

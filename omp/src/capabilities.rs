//! Capabilities report of the full application: the core probes of `omp_core::capabilities` plus the render GPU
//! adapters and the denoiser library, which only this crate can reach.

pub use omp_core::capabilities::*;

use serde_json::{Value, json};
use std::sync::OnceLock;

/// Probe everything this build can report. Never spawns a helper unless `level` is [`Level::ProbeHelpers`].
pub fn probe(level: Level) -> Capabilities {
    omp_render::register();
    let mut caps = probe_core(level);
    let (group, adapters) = probe_gpu_render();
    caps.groups.insert("gpu_render".into(), group);
    caps.gpu_adapters = adapters;
    caps.groups.insert("oidn".into(), probe_oidn());
    caps
}

/// The report at [`Level::Default`], computed once per process.
pub fn probe_cached() -> &'static Capabilities {
    static CACHE: OnceLock<Capabilities> = OnceLock::new();
    CACHE.get_or_init(|| probe(Level::Default))
}

/// The render adapters, one entry per adapter (`<backend>:<index>`), at most one selected, plus the per-adapter detail.
fn probe_gpu_render() -> (Group, Vec<Value>) {
    use crate::render::device::{DeviceOptions, RenderDevice, enumerate, requested_renderer};
    let requested = requested_renderer();
    let selected = RenderDevice::create(&DeviceOptions { allow_software: true, ..Default::default() });
    let mut group = Group::new(Vec::new()).with("requested", requested.map(Value::from).unwrap_or(Value::Null));
    let mut detail = Vec::new();
    match enumerate() {
        Ok(list) => {
            let sel = selected.as_ref().ok().map(|d| d.adapter.get_info());
            for (i, (a, caps)) in list.iter().enumerate() {
                let info = a.get_info();
                let is_selected = sel.as_ref().is_some_and(|s| {
                    s.name == info.name && s.backend == info.backend && s.device == info.device && s.vendor == info.vendor
                });
                let id = format!("{}:{i}", caps.adapter.backend.to_lowercase());
                let mut e = BackendStatus::new(&id);
                e.available = true;
                e.selected = is_selected;
                if !is_selected {
                    e.reason = Some("another adapter was selected".to_string());
                }
                e.version = Some(caps.adapter.name.clone());
                group.entries.push(e);
                detail.push(json!({
                    "index": i,
                    "id": id,
                    "selected": is_selected,
                    "f64": a.features().contains(wgpu::Features::SHADER_F64),
                    "caps": caps,
                }));
            }
            if group.entries.is_empty() {
                group = group.with("reason", "no adapter found");
            } else if sel.is_none() {
                group = group.with("reason", "no adapter could be opened as a render device");
            }
        }
        Err(e) => group = group.with("reason", e.to_string()),
    }
    (group, detail)
}

/// Intel Open Image Denoise: additive, loaded at run time from the package or a user-supplied library.
fn probe_oidn() -> Group {
    use crate::render::oidn;
    let why = oidn::unavailable_reason().unwrap_or_else(|| "library not found".to_string());
    let e = BackendStatus::additive("oidn", oidn::available(), &why).version(oidn::version()).path(oidn::library_path());
    Group::new(vec![e])
}
